# 阶段 3b：后端服务（数据库、配对流程、接口、后台任务） Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 把已有的三个核心库（个人 agent、匹配算法、agent 互聊）接成一个能跑的服务：存数据、按 PRD 第 9 到 12 节推进每个配对的流程、对手机网页提供接口，并能用虚拟用户从注册一直走到见面反馈。

**Architecture:** 流程规则写成不碰数据库的纯函数（配对状态机、约时间的计算、可靠度），数据库层只负责存取，这样规则可以脱离数据库测试。后台任务不用消息队列：一个 `tick(now)` 函数把所有到期的事情做一遍（每日匹配、推进互聊、处理超时、发通知），由一个常驻进程每分钟调用一次；测试里直接用假时钟调用它。所有调用模型的地方都通过已有的 `matchmaker.llm`，测试和模拟只用假模型。

**Tech Stack:** Python 3.12、FastAPI、SQLAlchemy 2（PostgreSQL；测试用内存 SQLite）、pydantic v2、uvicorn、pytest、httpx（测试接口）。新增依赖：`fastapi`、`uvicorn`、`sqlalchemy>=2`、`psycopg[binary]`、`python-multipart`；开发依赖加 `httpx`。

**Spec:** `docs/2026-12-06-dating-app-prd.md` 第 8.5、8.6、9.1、9.3、9.4、9.6、10.3、10.4、10.6、11、12、14 节，以及 `docs/superpowers/plans/2026-12-06-phase3-api-contract.md`（接口约定，必须逐条照做）。

## Global Constraints

- 接口的地址、字段名、取值、错误码以接口约定为准。需要改动时先改那份文件并在汇报里写明。
- 所有时限取 `matchmaker.params.Params` 里已有的值（`decision_hours`、`owner_answer_hours`、`schedule_availability_hours`、`schedule_confirm_hours`、`self_arranged_feedback_days`、`feedback_answer_hours`、`max_active_matches` 等），不在代码里另写数字。
- 新配对只在每日匹配里产生（PRD 9.1）。档案更新后只做三件事：重算向量、重新校验这个用户进行中的配对、更新池子反馈。
- 展示之前结束的配对，双方都不会收到任何通知，也不会在任何接口里出现（PRD 10.4、9.6）。
- 任一方不愿意或超时：要等双方都做完决定（或超时）之后，两边才看到"这次没有匹配成功"，看不出是谁拒绝的（PRD 11.3）。
- 选择"不愿意"不影响可靠度；在时限内回答"不想说"不影响可靠度（PRD 9.3）。
- 展示前检查不通过的配对不展示，状态记为"待人工处理"（PRD 10.6）。
- 通知文字里不含任何个人信息（PRD 14.1）。这一阶段通知只写入数据库的发件箱并打日志，不真的发短信（阶段四）。
- 照片存在不公开的目录里，只通过带签名、1 小时有效的链接访问（PRD 14.3）。
- 登录验证码：这一阶段固定为 `000000`，且只在环境变量 `MATCHWELL_DEV_LOGIN=1` 时可用；没有这个变量时登录接口返回 503。真实短信在阶段四。
- 密钥、数据库密码只从环境变量读，不写进仓库。不接真实模型。只在本地提交，不推送。
- 不改 `src/matchmaker/matching/`、`src/matchmaker/evaluate.py`、`src/matchmaker/dialogue/`、`benchmarks/`、PRD。`src/matchmaker/intake/` 只做 Task 4 写明的那一处扩展。
- 用户时间一律按上海时区（`Asia/Shanghai`）理解；数据库里存带时区的时间。
- 同一个 `tick(now)` 连续调用两次，第二次不得重复产生配对、重复发通知或重复扣可靠度。

- **这一阶段不做**：真实短信、管理后台、举报和拉黑的接口、部署（阶段四）；个人 agent 入池后主动改写两段介绍、对新增硬条件的主动追问、手写文字模式下的提取（`intake` 的 README 里列为留给阶段三的事项，这里继续后延，在本包 README 里照样列出）；商家合作和订位（产品上还没定稿，PRD 第 18 节）。约见面仍是交换微信。

## Review Focus

1. **两个请求同时到达**：同一个用户连点两次"愿意见面"，或双方同时提交决定。期望：结果只算一次，状态不会错乱。（Task 7、Task 8）
2. **用户在流程中途删除账号或暂停**：删除时进行中的配对全部取消，对方按所处阶段看到对应的话；暂停不影响进行中的配对。（Task 7）
3. **主人超过 24 小时才回答、配对已经展示出去**：答案照常写入档案，按 9.6 重新校验。（Task 6）
4. **进程中途崩溃后重启**：`tick` 重新执行不会重复做已经做过的事。（Task 9）
5. **同一个人的多个配对同时到期**：一次只展示一个需要决定的配对，48 小时从展示那一刻起算，没展示的不计时。（Task 7）

---

## File Structure

```
src/matchmaker/service/
  __init__.py
  settings.py          Settings（数据库地址、照片目录、签名密钥、是否开发登录），从环境变量读
  clock.py             Clock 协议、SystemClock、FakeClock；SHANGHAI 时区
  tables.py            SQLAlchemy 表定义
  db.py                建引擎、建表、会话
  repo.py              存取函数（不含业务规则）
  lifecycle.py         配对状态机（纯函数）
  scheduling.py        约时间的重合计算（纯函数）
  reliability.py       可靠度的增减（纯函数）
  chat.py              个人 agent 接入：聊天、问主人、入池状态变化、池子反馈、向量
  matching_job.py      每日匹配
  dialogue_job.py      推进 agent 互聊、问主人、展示前检查
  matches.py           第四步队列、决定、约见面、反馈、暂停、删除
  notify.py            通知发件箱
  photos.py            照片存取和签名链接
  views.py             把数据库记录变成接口约定里的 JSON
  api.py               FastAPI 应用和全部路由
  worker.py            tick(now) 和常驻循环
  simulate.py          用虚拟用户走完整流程
  README.md
tests/service_helpers.py、test_service_lifecycle.py、test_service_scheduling.py、test_service_repo.py、
tests/test_service_chat.py、test_service_matching_job.py、test_service_dialogue_job.py、
tests/test_service_matches.py、test_service_api.py、test_service_worker.py、test_service_simulate.py
```

已有、只读使用的接口：

```python
# 个人 agent
IntakeEngine(extractor, responder, dictionary, params, *, pool_counter=None, pool_small_threshold=10)
  .start(user_id, as_of) -> StepResult；.step(state, user_message, as_of) -> StepResult；.set_photo_count(state, n) -> IntakeState
StepResult: state: IntakeState; reply: str; goal: Goal; rejected
IntakeState（pydantic，可整体存 JSON）: profile: Profile; ready_for_pool: bool; stage; transcript; awaiting; photo_count ……
# 匹配
MatchEngine(dictionary, params, *, vectors=None, context=None, reranker=None).assign_candidates(pool, as_of) -> list[MatchCandidate]
MatchCandidate: a_id < b_id; mutual; a_to_b; b_to_a; filter: PairResult; pending: Mapping[用户 id, 字段]
MatchContext(active_counts, active_pairs, blocked, history: {(a, b): PairHistory(times_paired, last_ended)}, reliability, waiting_days)
revalidate(a, b, stage: "before_shown"|"deciding"|"after_mutual_yes", dictionary, as_of) -> "keep"|"end_silently"|"end_not_matched"
compatible_count(user, pool, dictionary, as_of) -> int；pool_ready(pool, params, dictionary, as_of) -> bool
# 互聊（阶段 3a，见它的计划；如果开工时 3a 的分支还没合并，Task 6 先按下面的签名在 tests/ 里写一个最小的假实现，合并后换成真的）
DialogueEngine(dictionary, params, model=None).start(pending, a, b, as_of) -> DialogueState
  .resume(state, a, b, answers: Mapping[问题 id, OwnerAnswer], as_of) -> DialogueState；.approved_fields(state, user_id)
DialogueState: status: "in_progress"|"waiting_owner"|"finished"; owner_questions: list[OwnerQuestion]; turns; agenda
OwnerQuestion: id; user_id; item_id; kind: "fact"|"permission"|"custom"; field; text
OwnerAnswer: status: "answered"|"declined"|"expired"; extra_topic
build_display(state, viewer, other, dictionary, params, model, as_of, *, approved_other) -> Display(summary, match_points, uncertain, transcript)
check_display(state, a, b, displays, dictionary, as_of, *, approved) -> list[Violation]
```

---

### Task 1: 依赖、设置、时钟、数据库表、存取

**Files:**
- Modify: `pyproject.toml`（加依赖）
- Create: `src/matchmaker/service/__init__.py`、`settings.py`、`clock.py`、`tables.py`、`db.py`、`repo.py`
- Test: `tests/service_helpers.py`、`tests/test_service_repo.py`

**Interfaces:**
- Produces：

```python
class Clock(Protocol):  def now(self) -> datetime: ...          # 带时区
class FakeClock:        def __init__(self, start: datetime); def advance(self, **timedelta_kwargs)
def make_engine(url: str) -> Engine;  def create_all(engine);  def session_scope(engine) -> ContextManager[Session]
```

表（都有 `created_at`；JSON 列在 PostgreSQL 用 JSONB，在 SQLite 用 JSON）：

| 表 | 主要列 |
|---|---|
| `users` | `id`（`u_` 开头）、`phone`（唯一）、`status`（`onboarding`/`in_pool`/`paused`/`blocked`/`deleted`）、`reliability`、`waiting_since`（上次得到新配对的日期，或入池日期）、`wechat_id`、`intake_state`（JSON，整个 `IntakeState`，里面带档案）、`profile_version` |
| `sessions` | `token`（唯一）、`user_id`、`expires_at` |
| `messages` | `id`、`user_id`、`seq`（每个用户从 1 递增，`(user_id, seq)` 唯一）、`role`、`text` |
| `photos` | `id`（`p_` 开头）、`user_id`、`path`、`position` |
| `vectors` | `user_id`（主键）、`model`、`self_vec`、`want_vec`、`self_sha256`、`want_sha256` |
| `matches` | `id`（`m_` 开头）、`a_id`、`b_id`（`a_id < b_id`）、`record`（JSON，整个 `MatchRecord`，见 Task 2）、`status`、`occupies_slot`（布尔）、`ended_at`、`a_version`、`b_version`、`scores`（JSON）、`detail`（JSON，判断明细）、`dialogue_state`（JSON）、`displays`（JSON）；`version`（乐观锁，每次更新加 1） |
| `owner_questions` | `id`、`match_id`、`user_id`、`kind`、`field`、`text`、`status`（`queued`/`asked`/`answered`/`declined`/`expired`）、`asked_at`、`extra_topic` |
| `blocks` | `user_id`、`other_id`（这一阶段只建表，接口在阶段四） |
| `outbox` | `id`、`user_id`、`kind`、`dedupe_key`（唯一）、`sent_at` |
| `job_runs` | `name`、`run_key`（如每日匹配的日期；`(name, run_key)` 唯一） |

`repo.py` 只提供存取：按 id 取用户、存 `IntakeState`、追加消息、取某用户进行中的配对、带乐观锁更新配对（版本不符时抛 `StaleMatch`）等。业务规则不写在这里。

- [ ] **Step 1: 写失败的测试** `tests/test_service_repo.py`

```python
def test_create_user_and_roundtrip_intake_state(db):      # 存进去再取出来的 IntakeState 相等
def test_message_seq_increments_per_user(db):             # 两个用户各自从 1 开始
def test_update_match_with_stale_version_raises(db):      # 同一条配对读两次，先后更新，第二次抛 StaleMatch
def test_phone_is_unique(db)
def test_outbox_dedupe_key_is_unique(db):                 # 同一个 dedupe_key 第二次插入被忽略，返回 False
def test_job_run_key_is_unique(db)
def test_fake_clock_advances_and_is_timezone_aware()
```

- [ ] **Step 2: 运行确认失败。**
- [ ] **Step 3: 实现。** `tests/service_helpers.py` 提供 `db` fixture（内存 SQLite、`create_all`）、`clock` fixture（从 2026-12-06 09:00 上海时间开始）、把虚拟用户池里的档案直接写成"已入池"用户的 `seed_users(db, profiles)`。
- [ ] **Step 4: 运行确认通过；全量测试不坏。**
- [ ] **Step 5: 提交** `git commit -m "feat: 后端的设置、时钟、数据库表和存取"`

---

### Task 2: 配对状态机（纯函数）

**Files:**
- Create: `src/matchmaker/service/lifecycle.py`、`reliability.py`
- Test: `tests/test_service_lifecycle.py`

**Interfaces:**
- Produces：

```python
Status = Literal["assigned", "dialogue", "waiting_owner", "review", "ready", "deciding", "scheduling",
                 "plan_proposed", "arranged", "awaiting_feedback", "ended"]
Result = Literal["hard_fail", "not_matched", "schedule_failed", "met", "not_met", "inconsistent",
                 "no_feedback", "cancelled"]
class Slot(BaseModel): date: date; period: Literal["morning", "afternoon", "evening"]
class Availability(BaseModel): slots: list[Slot]; districts: list[str]; wechat_id: str
class Plan(BaseModel): date: date | None; period: str | None; district: str | None; self_arranged: bool = False
class Feedback(BaseModel): met: Literal["yes", "rescheduled", "no"]; new_date: date | None = None
                           meet_again: bool | None = None; as_described: bool | None = None
class Side(BaseModel):
    decision: Literal["unshown", "deciding", "yes", "no", "timeout"] = "unshown"
    shown_at: datetime | None = None;  reject_reason: str | None = None;  reject_note: str | None = None
    availability: Availability | None = None;  availability_round: int = 0
    plan_accepted: bool | None = None;  feedback: Feedback | None = None;  cancel_seen: str | None = None
class MatchRecord(BaseModel):
    id: str; a_id: str; b_id: str; status: Status = "assigned"; result: Result | None = None
    sides: dict[str, Side]; plan: Plan | None = None; schedule_round: int = 1
    stage_started_at: datetime; meet_date: date | None = None; owner_wait_started_at: datetime | None = None
class Effect(BaseModel): kind: Literal["notify", "reliability", "exchange_wechat"]; user_id: str; detail: str = ""; delta: float = 0.0

def apply(m: MatchRecord, event: Event, now: datetime, params: Params) -> tuple[MatchRecord, list[Effect]]
def due(m: MatchRecord, now: datetime, params: Params) -> list[Event]          # 到期该发生的超时事件
def occupies_slot(m: MatchRecord) -> bool                                       # assigned 到 plan_proposed 为真
def user_status(m: MatchRecord, user_id: str) -> str | None                     # 接口约定里的 status；None 表示这个用户看不到
def result_text(m: MatchRecord, user_id: str) -> str | None
# reliability.py
def adjust(current: float, delta: float, params: Params) -> float               # 夹在 reliability_min 和 reliability_initial 之间
```

事件（都是小的 pydantic 类）和规则。不在表里的"状态 + 事件"组合一律抛 `InvalidTransition`。

| 当前状态 | 事件 | 结果 |
|---|---|---|
| `assigned` | `DialogueStarted` | → `dialogue` |
| `dialogue` | `OwnerAsked` | → `waiting_owner`，记 `owner_wait_started_at`；给被问的人发 `notify(question)` |
| `waiting_owner` | `OwnerResolved` | → `dialogue` |
| `waiting_owner` | 超时 `OwnerTimeout`（`owner_answer_hours`） | → `dialogue`；没回答的人可靠度减一次（回答了"不想说"的不减） |
| `dialogue` | `DialogueFinished(check_ok=True)` | → `ready` |
| `dialogue` | `DialogueFinished(check_ok=False)` | → `review` |
| 展示之前的任何状态 | `HardFail` | → `ended`，`hard_fail`，没有任何通知 |
| `ready` 或 `deciding` | `Shown(user)` | 这个人的 `decision` 变 `deciding`，记 `shown_at`；状态 → `deciding`；发 `notify(new_match)` |
| `deciding` | `Decided(user, yes/no, reason, note)` | 记下。然后按下面的"决定的合并"处理 |
| `deciding` | 超时 `DecisionTimeout(user)`（从这个人的 `shown_at` 起 `decision_hours`） | 这个人记 `timeout`。可靠度减一次，**除非对方已经选了"不愿意"**。然后按"决定的合并"处理 |
| `deciding` | `HardFail` | → `ended`，`not_matched`，双方看到"这次没有匹配成功" |
| `scheduling` | `AvailabilitySubmitted(user, slots, districts, wechat_id)` | 记下；双方都交了就由调用方算方案并发 `PlanComputed` |
| `scheduling` | `PlanComputed(plan)` | 有重合 → `plan_proposed`，双方 `notify(confirm_plan)`；没有重合且是第 1 轮 → 清空双方的空闲时间，`schedule_round = 2`，双方 `notify(availability)`；没有重合且是第 2 轮 → `arranged`，方案为"自己约"，`exchange_wechat`，`meet_date = 今天 + self_arranged_feedback_days` |
| `scheduling` | 超时（`schedule_availability_hours`） | → `ended`，`schedule_failed`；没交的人可靠度减一次；双方都被告知 |
| `plan_proposed` | `PlanAnswered(user, accept)` | 双方都接受 → `arranged`，`exchange_wechat`，`meet_date = 方案日期`；任一方不接受 → 回到 `scheduling` 开新一轮（已是第 2 轮则按"没有重合且是第 2 轮"处理） |
| `plan_proposed` | 超时（`schedule_confirm_hours`） | → `ended`，`schedule_failed`；没回应的人可靠度减一次 |
| `arranged` | 到了 `meet_date` 的第二天 | → `awaiting_feedback`，双方 `notify(feedback)` |
| `awaiting_feedback` | `FeedbackSubmitted(user, met, new_date, meet_again, as_described)` | `met="rescheduled"`：`meet_date = new_date`，回到 `arranged`；否则记下，双方都交了就结束（见下） |
| `awaiting_feedback` | 超时（`feedback_answer_hours`） | 按已有的反馈结束；一个都没有 → `no_feedback`。不影响可靠度 |
| 任何未结束的状态 | `Cancelled(user, why)`（删除账号、被管理员暂停、拉黑） | → `ended`，`cancelled`。对方看到什么：展示之前什么都看不到；决定阶段"这次没有匹配成功"；双方同意之后"对方暂时无法继续，这次见面取消了" |

**决定的合并**（`deciding` 状态下每次有人决定或超时之后）：
- 一方是"不愿意"或超时，另一方还是 `unshown`：立刻 `ended`、`not_matched`，另一方永远看不到这个配对，不通知。
- 双方都有了结果（`yes`/`no`/`timeout`）：都是 `yes` → `scheduling`，双方 `notify(availability)`；否则 → `ended`、`not_matched`，双方 `notify(result)`。
- 其余情况（一方有结果，另一方 `deciding`）：保持 `deciding`，先决定的一方看到"等待对方决定"。

**反馈的结束**：双方都说见了，或一方说见了而另一方没回答 → `met`；双方都说没见 → `not_met`；一方说见了一方说没见 → `inconsistent`。

每完成一次按时的决定、回答或反馈，这个人的可靠度加一次 `reliability_reward`（用 `Effect(kind="reliability", delta=+…)` 表示）。

`user_status` 的对应（接口约定里的表）：`ready` 及之前、`review` → `None`；`deciding`：自己是 `deciding` → `deciding`，自己已有结果 → `waiting_other`，自己是 `unshown` → `None`；`scheduling`：自己没交 → `availability`，交了 → `waiting_availability`；`plan_proposed`：自己没答 → `confirm_plan`，答了 → `waiting_plan`；`arranged` → `arranged`；`awaiting_feedback`：自己没交 → `feedback`，交了 → `arranged`；`ended`：`hard_fail` → `None`，一方先拒绝而自己从没被展示过 → `None`，其余 → `ended`。

- [ ] **Step 1: 写失败的测试**（每条规则至少一个，下面是必须有的）

```python
def test_happy_path_to_met():                 # assigned → … → ended(met)，核对每一步的状态和 Effect
def test_no_while_other_unshown_ends_silently_and_other_never_sees_it():
    m, fx = apply(shown(m0, "w1"), Decided(user="w1", decision="no"), NOW, P)
    assert m.status == "ended" and m.result == "not_matched" and user_status(m, "m1") is None and not notifies(fx, "m1")
def test_no_while_other_deciding_waits_then_both_see_result():
    # w1 说不；状态仍是 deciding，m1 仍看到 deciding；m1 说愿意后 → ended，双方都 notify(result)，result_text 两边相同
def test_timeout_after_other_said_no_does_not_cost_reliability():
def test_timeout_costs_reliability_once():
def test_declining_does_not_change_reliability():      # 说"不愿意"的人：没有负的 reliability Effect
def test_decision_clock_starts_at_shown_at_per_side(): # w1 周一展示、m1 周二展示：due() 在周三只给出 w1 的超时
def test_hard_fail_before_shown_is_silent_and_in_deciding_shows_not_matched():
def test_no_overlap_twice_falls_back_to_self_arranged_with_wechat_exchange():
def test_plan_rejected_starts_second_round():
def test_availability_timeout_ends_schedule_failed_and_penalises_only_the_silent_side():
def test_feedback_combinations(): @parametrize 见上面"反馈的结束"的四种 + 都没回答
def test_rescheduled_feedback_moves_meet_date_and_asks_again():
def test_cancel_visibility_by_stage(): @parametrize 展示前 / 决定中 / 同意后
def test_occupies_slot_until_wechat_exchanged():
def test_invalid_transition_raises():         # ended 状态下 Decided → InvalidTransition
def test_due_is_empty_right_after_apply_of_the_due_event():   # 超时事件处理完后不再重复给出
def test_reliability_adjust_is_clamped()
```

- [ ] **Step 2 到 4：** 运行确认失败、实现、运行确认通过。
- [ ] **Step 5: 提交** `git commit -m "feat: 配对流程状态机和可靠度"`

---

### Task 3: 约时间的计算（纯函数）

**Files:**
- Create: `src/matchmaker/service/scheduling.py`
- Test: `tests/test_service_scheduling.py`

**Interfaces:**
- Consumes：Task 2 的 `Slot`、`Availability`、`Plan`（定义在 `lifecycle.py`）。
- Produces：

```python
def propose(a: Availability, b: Availability, today: date) -> Plan | None
def validate_availability(av: Availability, today: date, districts: Sequence[str]) -> list[str]   # 返回问题列表
```

- `propose`：取双方都有的时间段里最早的一个（同一天按上午、下午、晚上的顺序），且日期在今天之后；区取双方都选了的区里按字典顺序的第一个。时间或区任一没有重合返回 `None`。
- `validate_availability`：至少 1 个时间段、至少 1 个区；日期在明天到 14 天后之间；区必须是上海的区（从字段字典取）；微信号 6 到 20 位，以字母开头，只含字母、数字、下划线、减号。

- [ ] **Step 1: 写失败的测试**

```python
def test_earliest_common_slot_and_common_district()
def test_no_common_time_returns_none();  def test_no_common_district_returns_none()
def test_same_day_prefers_morning_then_afternoon_then_evening()
def test_slot_today_or_in_the_past_is_ignored()
def test_result_is_independent_of_argument_order():      # propose(a, b) == propose(b, a)
def test_validate_rejects_far_dates_unknown_district_bad_wechat_and_empty_lists()
```

- [ ] **Step 2 到 4：** 运行确认失败、实现、运行确认通过。
- [ ] **Step 5: 提交** `git commit -m "feat: 约见面的时间和区域重合计算"`

---

### Task 4: 个人 agent 接入

**Files:**
- Create: `src/matchmaker/service/chat.py`、`photos.py`、`notify.py`
- Modify: `src/matchmaker/intake/engine.py`、`state.py`、`controller.py`、`src/matchmaker/prompts/intake_extract.md`（只为下面的 `ask_owner`）
- Test: `tests/test_service_chat.py`、`tests/test_intake_owner_question.py`

**Interfaces:**
- 个人 agent 的扩展（唯一允许对 `intake` 的改动）：

```python
# IntakeEngine 新增
def ask_owner(self, state: IntakeState, question_id: str, kind: Literal["fact", "permission", "custom"],
              field: str | None, text: str) -> StepResult
    # 追加一条 agent 消息（固定前缀"有位可能合适的对象想了解："加 text），把 awaiting 设为新的 Goal 种类 "owner_question"
    #（Goal 新增字段 question_id、owner_kind）。之后的 step 照常提取。
# StepResult 新增
owner_outcome: OwnerOutcome | None      # 只在上一轮 awaiting 是 owner_question 时有值
class OwnerOutcome: question_id: str; status: Literal["answered", "declined", "pending"]; extra_topic: str | None
```

  `owner_outcome` 的判定（在确定性代码里）：`fact`：这一轮之后该字段已知且已确认 → `answered`；记为拒绝回答 → `declined`。`permission`：用户肯定 → `answered`，否定 → `declined`。`custom`：这一轮新增了补充事实 → 走已有的确认流程，确认后 → `answered` 并带上话题；用户表示不想说（提取提示词里为这种情况新增信号 `wont_say`）→ `declined`。其余 → `pending`（下一轮继续判定，直到用户转去说别的，那时仍是 `pending`，问题留在队列里等超时）。

- 服务层：

```python
class ChatService:
    def __init__(self, db_engine, intake: IntakeEngine, dictionary, params: Params, clock: Clock,
                 embedder: EmbeddingModel | None, on_profile_changed: Callable[[Session, str], None]): ...
    def history(self, user_id: str, after: int | None) -> list[MessageRow]     # 新用户第一次调用时先生成开场白
    def send(self, user_id: str, text: str) -> list[MessageRow]
    def post_system_message(self, session, user_id: str, text: str) -> None    # "有新的配对可以看了"之类
    def enqueue_owner_questions(self, session, match_id: str, questions: Sequence[OwnerQuestion]) -> None
```

`send` 做的事，按顺序：存用户消息 → `intake.step` → 存回复 → 存新的 `IntakeState` → 如果有 `owner_outcome` 且不是 `pending`，更新 `owner_questions` 表 → 如果现在没有在等回答的问题、队列里还有这个用户的 `queued` 问题，调用 `ask_owner` 问下一个并存这条消息 → 处理状态变化：

| 变化 | 处理 |
|---|---|
| `ready_for_pool` 从假变真 | `users.status = in_pool`，`waiting_since = 今天`；池子人数没到门槛时发一条系统消息"正在等更多人加入，匹配开始时会通知你" |
| `ready_for_pool` 从真变假 | `users.status = onboarding`（进行中的配对不动） |
| 档案内容变了（`profile_version` 增加） | 两段文字有变化时重算向量（`embedder` 为 `None` 时跳过）；调用 `on_profile_changed`（Task 6 接上重新校验） |
| `stage == "blocked"` | `users.status = blocked` |

- 池子反馈：构造 `IntakeEngine` 时传入 `pool_counter`，实现为对当前所有 `in_pool` 用户调用 `compatible_count`。
- 同一用户的多个问题：通知只发一次（`outbox` 的 `dedupe_key` 用"用户 + 日期 + question"），问题在聊天里一个一个问。
- `photos.py`：`save(user_id, data, content_type) -> PhotoRow`（最多 3 张，只收 JPEG、PNG，不超过 8 MB，校验文件头）、`delete`、`signed_url(photo_id, now) -> str`、`verify(photo_id, exp, sig, now) -> bool`（HMAC-SHA256，密钥来自设置）。照片数变化后调用 `intake.set_photo_count` 并存状态。
- `notify.py`：`enqueue(session, user_id, kind, dedupe_key) -> bool`；`kind` 取 `question`、`new_match`、`result`、`availability`、`confirm_plan`、`feedback`、`meet_reminder`、`pool_open`。固定的中文文案表，文案里没有任何个人信息。

- [ ] **Step 1: 写失败的测试**

```python
# tests/test_intake_owner_question.py（用 intake_helpers 的脚本模型）
def test_ask_owner_appends_message_and_sets_awaiting()
def test_fact_question_answered_and_declined()
def test_permission_question_affirm_and_deny()
def test_custom_question_answer_becomes_confirmed_extra_fact_with_topic()
def test_custom_question_wont_say_is_declined()
def test_unrelated_reply_leaves_outcome_pending()
def test_existing_intake_tests_unchanged():              # 全量 intake 测试仍通过（在 Step 4 里跑）

# tests/test_service_chat.py
def test_first_history_call_creates_greeting_once()
def test_send_persists_both_messages_and_state()
def test_user_becomes_in_pool_when_ready_and_leaves_when_not()
def test_profile_change_triggers_callback_and_vector_refresh_only_when_texts_change()
def test_owner_questions_are_asked_one_at_a_time_and_notified_once()
def test_owner_answer_updates_question_row()
def test_underage_user_is_blocked()
def test_photo_limits_types_and_signed_url_expiry()
def test_notification_texts_contain_no_personal_data():   # 文案表里没有占位符
def test_send_rejects_empty_and_overlong_text()
```

- [ ] **Step 2 到 4：** 运行确认失败、实现、运行确认通过（含全量测试）。
- [ ] **Step 5: 提交** `git commit -m "feat: 个人 agent 接入服务（聊天、问主人、入池状态、照片、通知发件箱）"`

---

### Task 5: 每日匹配

**Files:**
- Create: `src/matchmaker/service/matching_job.py`
- Test: `tests/test_service_matching_job.py`

**Interfaces:**
- Produces：`def run_daily_matching(session, dictionary, params: Params, today: date, *, reranker=None) -> list[str]`（返回新配对的 id）

做法：
1. `job_runs` 里已有 `("daily_matching", today)` 就直接返回空列表；否则先插入这一行再做事（同一事务）。
2. 池子 = 所有 `in_pool` 用户的档案（档案里的 `status` 设为 `in_pool`）。暂停的用户不在池子里。
3. 从数据库构造 `MatchContext`：`active_counts`、`active_pairs`（`occupies_slot` 为真的配对）、`blocked`、`history`（每对已结束的次数和最后结束日期）、`reliability`、`waiting_days`（今天减 `waiting_since`）。
4. 向量从 `vectors` 表读；指纹和当前文字不符的当作没有。
5. `MatchEngine(...).assign_candidates(pool, today)`。池子没到门槛时它返回空列表。池子第一次达到门槛的那天，给所有 `in_pool` 用户发 `pool_open` 通知（只发一次）。
6. 每个结果建一条配对：`a_version`、`b_version`、分数、判断明细、待确认清单，`MatchRecord(status="assigned")`；双方的 `waiting_since` 更新为今天。

- [ ] **Step 1: 写失败的测试**

```python
def test_creates_matches_with_versions_scores_and_pending(db):     # 用 launch 池子的 200 人
def test_second_run_same_day_creates_nothing(db)
def test_respects_capacity_from_existing_active_matches(db):       # 已有 3 个进行中配对的人不出现在新配对里
def test_cooldown_and_max_pairings_come_from_history(db)
def test_paused_and_onboarding_users_are_not_matched(db)
def test_pool_below_minimum_creates_nothing_and_pool_open_is_sent_once_when_reached(db)
def test_no_hard_violation_in_created_matches(db):                 # 对每个新配对调用 hard_filter，全部通过
def test_stale_vectors_are_ignored(db)
```

- [ ] **Step 2 到 4：** 运行确认失败、实现、运行确认通过。
- [ ] **Step 5: 提交** `git commit -m "feat: 每日匹配任务"`

---

### Task 6: 推进 agent 互聊

**Files:**
- Create: `src/matchmaker/service/dialogue_job.py`
- Test: `tests/test_service_dialogue_job.py`

**Interfaces:**
- Produces：

```python
def advance_dialogues(session, deps: Deps, now: datetime) -> None      # 推进所有 assigned、dialogue、waiting_owner 的配对
def on_profile_changed(session, deps: Deps, user_id: str, now: datetime) -> None   # 重新校验这个用户进行中的配对
```

`Deps` 是一个小的数据类，装 `dictionary`、`params`、`dialogue_params`、`dialogue_engine`、`chat_service`、`summary_model`。

`advance_dialogues` 对每个配对：
- `assigned`：`dialogue_engine.start(待确认清单, a, b, 今天)`，存 `dialogue_state`，发 `DialogueStarted`。
- 对话状态是 `waiting_owner`：把还没入队的问题交给 `chat_service.enqueue_owner_questions`，发 `OwnerAsked`。
- 配对在 `waiting_owner`：收集这个配对所有问题的状态；已 `answered` 或 `declined` 的、以及超过 `owner_answer_hours` 的（记为 `expired`）组成 `answers`，有任何一个可以处理就调用 `resume`。`resume` 之前先对这一对做一次 `revalidate(..., "before_shown")`，结果是 `end_silently` 就发 `HardFail`，不再继续。
- 对话 `finished`：再做一次 `revalidate`；通过后给双方各建 `Display`，跑 `check_display`，存 `displays`，发 `DialogueFinished(check_ok=没有违规)`。
- 对话的轮数上限用 `Params.agent_turn_cap`（构造 `DialogueParams` 时覆盖它的 `max_turns_per_side`）。

`on_profile_changed`：对这个用户所有未结束的配对，按所处阶段调用 `revalidate`（`ready` 及之前和 `review` 用 `before_shown`，`deciding` 用 `deciding`，其余用 `after_mutual_yes`），`end_silently` 和 `end_not_matched` 都发 `HardFail`（状态机按阶段决定对方看到什么）。

- [ ] **Step 1: 写失败的测试**

```python
def test_assigned_match_with_nothing_pending_goes_straight_to_ready(db)
def test_unknown_fact_enqueues_owner_question_and_waits(db)
def test_owner_answer_resumes_and_reaches_ready(db)
def test_owner_answer_that_breaks_hard_condition_ends_silently_without_any_notification(db):
    # 女方要求接受宠物，男方回答"不接受" → 配对 ended(hard_fail)；outbox 里没有给任何一方关于这个配对的通知；接口视图里双方都看不到
def test_owner_timeout_resumes_with_expired_and_item_is_uncertain_in_display(db)
def test_wont_say_does_not_cost_reliability_but_silence_does(db)
def test_display_check_failure_goes_to_review_and_is_not_visible(db):    # 用 monkeypatch 让 check_display 返回一条违规
def test_late_answer_after_shown_revalidates_per_stage(db):              # 决定中发现不满足 → ended(not_matched)，双方看到"这次没有匹配成功"
def test_advance_twice_is_idempotent(db)
```

- [ ] **Step 2 到 4：** 运行确认失败、实现、运行确认通过。
- [ ] **Step 5: 提交** `git commit -m "feat: 推进 agent 互聊、问主人、重新校验和展示前检查"`

---

### Task 7: 第四步队列、决定、约见面、反馈、暂停和删除

**Files:**
- Create: `src/matchmaker/service/matches.py`、`views.py`
- Test: `tests/test_service_matches.py`

**Interfaces:**
- Produces：

```python
class MatchService:
    def refresh_queue(self, session, user_id: str, now) -> None      # 这个用户没有 deciding 的配对时，展示队列里的下一个
    def list_for(self, session, user_id: str, now) -> list[dict]     # 接口约定 GET /api/matches
    def card(self, session, user_id: str, match_id: str, now) -> dict
    def decide(self, session, user_id, match_id, decision, reason, note, now) -> str
    def submit_availability(self, session, user_id, match_id, availability, now) -> str
    def answer_plan(self, session, user_id, match_id, accept, now) -> str
    def submit_feedback(self, session, user_id, match_id, feedback, now) -> str
    def pause(self, session, user_id) -> None;  def resume(self, session, user_id) -> None
    def delete_account(self, session, user_id, now) -> None
    def apply_effects(self, session, match, effects: Sequence[Effect], now) -> None
```

- **待看队列**（PRD 11.2）：这个用户所有 `ready` 或 `deciding`（自己还是 `unshown`）的配对，对方已经做了决定的排前面，其余按双向分从高到低，同分按配对 id。用户当前没有自己处于 `deciding` 的配对时，取队首发 `Shown(user)`。
- 每个写操作：读配对 → 检查 `user_status` 是否允许这个操作（不允许抛 `NotYourTurn`）→ `lifecycle.apply` → 带乐观锁保存 → `apply_effects` → 需要时 `refresh_queue`。遇到 `StaleMatch` 重读重试，最多 3 次。同一个人对同一个配对重复提交相同的决定，第二次返回当前状态，不报错也不重复计算。
- `apply_effects`：`notify` 写发件箱（`dedupe_key` 用"配对 + 用户 + 种类 + 轮次"），同时在聊天里发一条系统消息；`reliability` 用 `reliability.adjust` 更新用户；`exchange_wechat` 不做别的，卡片视图从此带上对方的微信号。
- 双方都交了空闲时间后，调用 `scheduling.propose` 并发 `PlanComputed`。
- `delete_account`：对所有未结束的配对发 `Cancelled`；删除这个用户的消息、照片文件、向量、会话；`users` 行保留 id，`status = deleted`，手机号、微信号、`intake_state` 清空（留着 id 是为了历史配对记录里的冷却期还能算）。
- `views.py`：按接口约定生成 JSON。卡片里的对话记录把 `speaker` 换成 `mine` / `theirs`；照片用签名链接；`wechat` 只在 `arranged` 及之后有值；`ended` 的配对不带照片、总结和对话。

- [ ] **Step 1: 写失败的测试**

```python
def test_only_one_match_is_shown_at_a_time_and_next_appears_after_deciding(db)
def test_queue_puts_matches_where_other_already_decided_first(db)
def test_unshown_matches_have_no_deadline_and_do_not_time_out(db)
def test_decide_twice_is_idempotent_and_conflicting_second_decision_is_rejected(db)
def test_both_yes_moves_to_availability_and_wechat_is_hidden_until_arranged(db)
def test_card_of_other_users_match_is_not_found(db)
def test_availability_overlap_proposes_plan_and_both_accept_exchanges_wechat(db)
def test_no_overlap_twice_goes_to_self_arranged(db)
def test_feedback_flow_and_reward(db)
def test_pause_keeps_active_matches_and_blocks_new_ones(db)
def test_delete_account_cancels_matches_and_other_side_sees_stage_appropriate_text(db)
def test_delete_account_removes_personal_data_but_keeps_pair_history(db)
def test_reject_reason_is_stored_and_never_appears_in_any_view_of_the_other_user(db)
def test_concurrent_decisions_from_both_users_resolve_once(db):       # 两个会话各读一次再各写一次，最终状态正确、通知不重复
def test_views_match_contract_shapes(db):                             # 逐个字段核对接口约定里的例子
```

- [ ] **Step 2 到 4：** 运行确认失败、实现、运行确认通过。
- [ ] **Step 5: 提交** `git commit -m "feat: 第四步队列、决定、约见面、反馈、暂停和删除"`

---

### Task 8: HTTP 接口和登录

**Files:**
- Create: `src/matchmaker/service/api.py`
- Test: `tests/test_service_api.py`

**Interfaces:**
- Produces：`def create_app(settings: Settings, *, clock: Clock | None = None, models: Models | None = None) -> FastAPI`。`Models` 装提取、回复、向量、互聊、总结用的模型；不传时全部用假模型。

实现接口约定里的每一个接口。要点：
- 登录：`MATCHWELL_DEV_LOGIN=1` 时验证码固定 `000000`；否则 `POST /api/auth/code` 和 `/login` 返回 503。手机号必须是 11 位、1 开头。token 用 `secrets.token_urlsafe(32)`，有效期 30 天，库里只存它的 SHA-256。
- 同一手机号每分钟最多请求 1 次验证码、每小时最多 5 次登录失败，超过返回 429。
- 所有业务异常统一转成接口约定的错误格式：`NotYourTurn` → 409，找不到或不属于自己 → 404，校验失败 → 422，`blocked` 用户访问除 `GET /api/me` 以外的接口 → 403。
- `GET /api/me` 的 `todo` 顺序：`decide`、`confirm_plan`、`availability`、`feedback`、`chat`、`photo`。
- 每个请求一个数据库事务；`GET /api/matches` 和 `GET /api/me` 先调用 `refresh_queue`。
- 允许跨域的来源从设置里读（开发时是网页的本地地址）。

- [ ] **Step 1: 写失败的测试**（用 `httpx` 的 `ASGITransport`，内存数据库，假时钟）

```python
def test_login_requires_dev_flag(app_without_dev_login):        # 503
def test_login_creates_user_once_and_returns_token()
def test_wrong_code_and_rate_limits()
def test_every_protected_route_rejects_missing_token():         # 遍历 app.routes，除登录、meta、照片链接外都返回 401
def test_chat_roundtrip_and_after_param()
def test_photo_upload_limits_and_signed_link_without_auth()
def test_expired_or_tampered_photo_link_is_rejected()
def test_profile_view_shape()
def test_full_flow_between_two_users_through_the_api():
    # 两个已入池用户 + 一条 ready 的配对：GET matches → decision yes ×2 → availability ×2 → plan accept ×2 → 卡片出现对方微信
    # → 时钟拨到见面第二天并 tick → feedback ×2 → ended(met)
def test_wrong_state_returns_409_and_other_users_match_returns_404()
def test_blocked_user_gets_403()
def test_delete_me_invalidates_token()
def test_error_body_shape_matches_contract()
def test_meta_lists_shanghai_districts()
```

- [ ] **Step 2 到 4：** 运行确认失败、实现、运行确认通过。
- [ ] **Step 5: 提交** `git commit -m "feat: HTTP 接口和登录"`

---

### Task 9: 后台 tick、全流程模拟、文档

**Files:**
- Create: `src/matchmaker/service/worker.py`、`simulate.py`、`README.md`
- Test: `tests/test_service_worker.py`、`tests/test_service_simulate.py`

**Interfaces:**
- Produces：

```python
def tick(db_engine, deps: Deps, now: datetime) -> TickReport
    # 顺序：① 上海时间过了每日匹配时刻（设置里配，默认 10:00）且今天还没跑 → run_daily_matching
    #       ② advance_dialogues  ③ 对每个未结束的配对处理 lifecycle.due(...) 给出的超时事件
    #       ④ 见面前一天发 meet_reminder  ⑤ 给有 ready 配对的用户 refresh_queue
def main() -> None            # python -m matchmaker.service.worker：每 60 秒调用一次 tick，异常只记日志不退出
def simulate(pool_path: Path, days: int, seed: int) -> dict       # python -m matchmaker.service.simulate
```

`simulate`：内存数据库和假时钟。个人 agent 用一个确定性的脚本提取器（被问到哪个字段，就按虚拟用户的真相直接产出对应的修改指令；"不想说"产出拒绝回答），不用每次调用都失败的假模型，否则主人的回答永远写不进档案。回复、互聊改写和总结不用模型（固定文字）。把池子里的档案直接写成已入池用户（每人随机拿掉 2 个非必填事实，留给互聊去问），然后每 15 分钟调用一次 `tick`，持续 `days` 天。每个虚拟用户按固定概率行动（由 `seed` 决定）：被问到时八成在几小时内回答真相、一成"不想说"、一成不理；看到配对后七成愿意、两成不愿意、一成不决定；约时间时随机给 3 到 6 个时间段和 2 到 4 个区；见面后九成给反馈。输出漏斗（配对数、展示数、双方同意数、约上数、已见面数）和各结束原因的数量，以及下面这些不变量的检查结果：

- 任何时刻没有人占用超过 `max_active_matches` 个名额。
- 每个用户任何时刻最多一个自己处于"决定中"的配对。
- 所有新配对都通过硬条件双向判断；同一对不超过 `max_pairings_per_pair` 次，两次之间不少于冷却期。
- 所有展示过的配对，`check_display` 的结果为空。
- 展示之前结束的配对，发件箱和聊天里没有任何一条提到它。
- 所有已结束的配对都有结果；没有配对卡在某个状态超过它的时限加 1 小时。
- 发件箱没有重复的 `dedupe_key`。

- [ ] **Step 1: 写失败的测试**

```python
def test_tick_runs_daily_matching_once_per_day_after_configured_time(db)
def test_tick_twice_at_same_time_changes_nothing(db):      # 第二次调用前后，配对表、发件箱、用户可靠度完全相同
def test_tick_processes_decision_timeouts_and_refreshes_queue(db)
def test_tick_sends_meet_reminder_once_the_day_before(db)
def test_tick_survives_an_exception_in_one_match_and_processes_the_rest(db)
def test_simulate_launch_pool_14_days_holds_all_invariants():
    r = simulate(LAUNCH_POOL, days=14, seed=20261206)
    assert r["invariant_violations"] == [] and r["funnel"]["matches"] > 0 and r["funnel"]["met"] > 0
def test_simulate_is_reproducible()
```

- [ ] **Step 2 到 4：** 运行确认失败、实现、运行确认通过。
- [ ] **Step 5: 写 README**：怎么在本地起服务（环境变量、建库、`uvicorn matchmaker.service.api:app`、起 worker）、配对状态图、每个后台动作、怎么跑模拟、这一阶段没做的（真实短信、管理后台、举报拉黑的接口、部署）。
- [ ] **Step 6: 全量验证并提交**

```bash
.venv/bin/pytest -q
.venv/bin/python -m matchmaker.service.simulate --pool benchmarks/matching/pools/launch.json --days 14 --seed 20261206
git commit -m "feat: 后台 tick、全流程模拟和文档"
```

预期：全部测试通过；模拟打印漏斗，不变量检查全部通过。

---

## 完成标准

- `.venv/bin/pytest -q` 全部通过。
- 模拟在 launch 池子上跑 14 天，所有不变量成立，漏斗里"已见面"大于 0。
- 接口约定里的每个接口都有测试，返回的形状和约定一致。
- 汇报里列出：每个任务的提交号、对接口约定的任何改动、和计划不一致的地方及原因、没有验证的部分（一定包括"没有接真实模型""没有在 PostgreSQL 上跑过"，除非确实跑了）。
