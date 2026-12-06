# 阶段 2a：匹配算法 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 实现 PRD 第 9 节的完整匹配算法（排除、软偏好打分、语义分、双向分、可开关的 LLM 精排、按名额分配），以及配套的重新校验、池子反馈和调参工具，并接入阶段一的匹配 benchmark。

**Architecture:** 新包 `matchmaker.matching`，全部是对内存中 `Profile` 的纯函数计算，不碰数据库。将来由数据库提供的状态（进行中的配对、历史、可靠度、等待天数）通过一个 `MatchContext` 传入；文本向量预先算好存成文件，匹配时只读取，所以匹配本身不联网、不调用模型。`MatchEngine` 实现阶段一的 `Matcher` 协议，可以直接被现有 benchmark 评分。

**Tech Stack:** Python 3.12、pydantic v2、pytest。不新增依赖（余弦相似度、百分位、相关系数都用标准库实现）。

**Spec:** `docs/2026-12-06-dating-app-prd.md` 第 9 节全部、8.5、13.2、14.5。阶段一的代码是本计划的基础，开工前先读 `src/matchmaker/evaluate.py`、`src/matchmaker/bench/matching/` 和 `src/matchmaker/synth/generator.py` 里与隐藏特征有关的部分。

本计划与阶段 2b（对话和提取 agent）并行开发，两边改的文件不重叠。**不要修改下面"File Structure"之外的已有文件**，尤其是 `tests/factories.py`、`README.md`、`src/matchmaker/bench/extraction/`、`src/matchmaker/llm/`。

## Global Constraints

- 阶段一计划的 Global Constraints 全部继续有效：Python ≥ 3.12；依赖只有 pydantic、pyyaml、openai、pytest；不调用 `date.today()`、`datetime.now()` 或未设种子的随机数；测试不联网；密钥只走环境变量。
- `matchmaker/matching/` 里除 `rerank.py` 和 `embed.py` 之外的模块不得调用任何模型。`rerank.py` 只在 `params.llm_rerank_enabled` 为真时被调用。
- 同样的输入（池子、向量、上下文、参数）必须得到同样的输出，包括列表顺序。所有排序都要有确定的并列规则（最后按用户 id）。
- 所有数值阈值从 `Params` 读取。
- 任何输出的配对都不得违反任一方已确认的硬条件，也不得包含格式校验不通过的档案（PRD 9.5）。
- `matchmaker/matching/` 不得读取 `*.traits.json`；隐藏特征只允许 `matchmaker/bench/` 和 `matchmaker/synth/` 使用。
- 只在本地提交，不推送。不修改 `docs/`。

## Review Focus

1. **部分用户没有向量**（新用户的向量还没算出来）：该方向的语义分为"无"，方向分只用结构分，不报错，也不把这个用户排除。（Task 2、Task 4）
2. **向量异常**：零向量的相似度记为 0；同一个文件里向量维度不一致时在读取阶段报出明确错误。（Task 2）
3. **软偏好落在没有定义容差的数值字段上**：按满足为 1、不满足为 0 处理。（Task 1）
4. **上下文里出现池子里没有的用户**（已删除账号的历史记录）：忽略，不报错。（Task 3）
5. **LLM 精排对部分配对失败**（解析失败、分数不在 0 到 1 之间、抛异常）：这些配对保留原分数；精排前后配对的集合完全相同，不会多也不会少。（Task 5）

---

## File Structure

```
src/matchmaker/params.py                      # 修改：新增 3 个参数
config/params.yaml                            # 修改：同上
src/matchmaker/matching/
  __init__.py                                 # 导出公开接口
  scoring.py                                  # 软偏好满足度、结构分、方向分、双向分
  semantic.py                                 # 向量、余弦相似度、全池参考分布、语义分
  context.py                                  # MatchContext、排除规则、开始匹配的门槛
  engine.py                                   # MatchCandidate、MatchEngine（实现 Matcher）
  rerank.py                                   # LLM 精排
  revalidate.py                               # PRD 9.6
  pool_feedback.py                            # PRD 8.5
  embed.py                                    # 给池子算向量并存文件；命令行
  README.md                                   # 怎么算向量、怎么跑评测和调参
src/matchmaker/prompts/rerank.md              # 精排提示词
src/matchmaker/bench/matching/__init__.py     # 修改：run 增加诊断指标
src/matchmaker/bench/matching/__main__.py     # 修改：--matcher engine、--vectors、--rerank-model
src/matchmaker/bench/matching/diagnostics.py  # 分数与隐藏特征契合度的相关性
src/matchmaker/bench/matching/tune.py         # 参数网格；命令行
tests/matching_helpers.py                     # 本计划的测试工具
tests/test_matching_*.py
```

---

### Task 1: 软偏好满足度和各级分数

**Files:**
- Modify: `src/matchmaker/params.py`, `config/params.yaml`
- Create: `src/matchmaker/matching/__init__.py`, `src/matchmaker/matching/scoring.py`, `tests/matching_helpers.py`
- Test: `tests/test_matching_scoring.py`

**Interfaces:**
- Consumes: `PrefResult`, `DirectionResult`, `fact_state`, `Profile`, `FieldDictionary`, `Params`
- Produces:
  ```python
  # Params 新增
  unknown_soft_satisfaction: float = 0.5
  ordered_enum_near_satisfaction: float = 0.5
  semantic_reference_max_samples: int = 200_000

  def satisfaction(result: PrefResult, other: Profile, dictionary: FieldDictionary,
                   as_of: date, params: Params) -> float | None      # 强度不是 soft 时返回 None
  def structural_score(direction: DirectionResult, other: Profile, dictionary: FieldDictionary,
                       as_of: date, params: Params) -> float         # 没有软偏好时为 1.0
  def unknown_penalty(unknown_hard_count: int, params: Params) -> float
  def direction_score(structural: float, semantic: float | None, unknown_hard_count: int, params: Params) -> float
  def mutual_score(a_to_b: float, b_to_a: float) -> float
  ```
  `tests/matching_helpers.py` 提供 `man(...)`、`woman(...)`（基于 `tests/factories.make_profile`，不修改它）和 `soft(id, field, op, value, weight)`。

满足度的定义（PRD 9.2 第 2 步）。用 `result.condition` 和 `result.weight`，也就是规则生效之后的条件和权重：

| 对方的事实 | 满足度 |
|---|---|
| 未知 | `params.unknown_soft_satisfaction` |
| 拒绝回答 | `params.declined_soft_satisfaction` |
| 数值字段，条件满足 | 1 |
| 数值字段，`<=` `>=` `between` `==` 不满足 | `max(0, 1 − 超出量 ÷ 容差)`。超出量是到最近边界的距离。容差取字段的 `tolerance`；没有则取 `tolerance_ratio × |被违反的边界值|`；两者都没有，或算出的容差为 0，则为 0 |
| 数值字段，`!=` | 满足为 1，不满足为 0 |
| 有序选项，`<=` `>=` | 满足为 1；差一级为 `params.ordered_enum_near_satisfaction`；差两级及以上为 0 |
| 有序选项的其他运算符、无序选项、区域、布尔 | 满足为 1，不满足为 0 |
| 标签，`contains_any` | 对方拥有的标签中命中的个数 ÷ 条件列出的标签个数 |

- 结构分 = Σ(权重 × 满足度) ÷ Σ(权重)，只算最终强度为 `soft` 的偏好。
- 未知惩罚 = `max(params.unknown_hard_penalty_floor, 1 − params.unknown_hard_penalty × 未知硬条件数)`。
- 方向分：`semantic` 不为 `None` 时为 `[alpha × 结构分 + (1 − alpha) × 语义分] × 未知惩罚`；为 `None` 时为 `结构分 × 未知惩罚`。
- 双向分 = `sqrt(a_to_b × b_to_a)`。

- [ ] **Step 1: 写失败的测试**

```python
@pytest.mark.parametrize("pref, facts, expected", [
    (soft("p", "height_cm", ">=", 175, 4), {"height_cm": 178}, 1.0),
    (soft("p", "height_cm", ">=", 175, 4), {"height_cm": 173}, 0.6),          # 容差 5
    (soft("p", "height_cm", ">=", 175, 4), {"height_cm": 165}, 0.0),
    (soft("p", "income_wan", ">=", 50, 3), {"income_wan": 41}, 0.4),          # 容差 0.3 × 50 = 15
    (soft("p", "age", "between", [28, 35], 3), {"birth_year": 1989}, 0.6),    # 37 岁，容差 5
    (soft("p", "education", ">=", "master", 3), {"education": "bachelor"}, 0.5),
    (soft("p", "education", ">=", "master", 3), {"education": "associate"}, 0.0),
    (soft("p", "smoking", "==", "never", 3), {"smoking": "occasionally"}, 0.0),
    (soft("p", "interests", "contains_any", ["coffee", "yoga", "hiking"], 2), {"interests": ["coffee"]}, 1 / 3),
    (soft("p", "accepts_pets", "==", True, 5), {}, 0.5),
    (soft("p", "income_wan", ">=", 50, 3), {"income_wan": {"status": "declined"}}, 0.25),
    (soft("p", "birth_year", ">=", 1990, 3), {"birth_year": 1989}, 0.0),      # 字段没有容差
])
def test_satisfaction(pref, facts, expected): ...     # 经 evaluate_direction 取得 PrefResult 再算，pytest.approx

def test_hard_and_waived_have_no_satisfaction(): ...  # 返回 None
def test_downgraded_preference_scores_with_rule_weight(): ...   # 规则 downgrade 后按软偏好计分，权重取规则的 weight

def test_structural_score():
    # 权重 4 满足度 0.6，权重 2 满足度 1.0 → (2.4 + 2.0) / 6
    assert structural_score(...) == pytest.approx(0.7333, abs=1e-4)
def test_structural_score_without_soft_preferences_is_one(): ...

def test_direction_and_mutual():
    p = Params()
    assert direction_score(0.8, 0.5, 0, p) == pytest.approx(0.71)
    assert direction_score(0.8, 0.5, 2, p) == pytest.approx(0.568)
    assert direction_score(0.8, 0.5, 7, p) == pytest.approx(0.355)            # 惩罚不低于 0.5
    assert direction_score(0.8, None, 0, p) == pytest.approx(0.8)
    assert mutual_score(0.81, 0.49) == pytest.approx(0.63)
    assert mutual_score(0.0, 0.9) == 0.0
```

- [ ] **Step 2: 运行，确认失败**　`.venv/bin/pytest tests/test_matching_scoring.py -v`
- [ ] **Step 3: 实现**（`Params` 新增三项，`config/params.yaml` 同步）
- [ ] **Step 4: 运行全部测试，确认通过**　`.venv/bin/pytest -q`
- [ ] **Step 5: 提交**　`git add -A && git commit -m "feat: 软偏好满足度、结构分、方向分和双向分"`

---

### Task 2: 向量和语义分

**Files:**
- Create: `src/matchmaker/matching/semantic.py`, `src/matchmaker/matching/embed.py`
- Test: `tests/test_matching_semantic.py`

**Interfaces:**
- Consumes: `EmbeddingModel`、`get_embedding_model`、`load_pool`、`eligible`
- Produces:
  ```python
  @dataclass(frozen=True)
  class UserVectors: self_vec: tuple[float, ...]; want_vec: tuple[float, ...]
  VectorStore = Mapping[str, UserVectors]
  class VectorError(ValueError)
  def cosine(u: Sequence[float], v: Sequence[float]) -> float          # 任一为零向量时为 0.0
  class SemanticReference:
      @classmethod
      def build(cls, pool: Sequence[Profile], vectors: VectorStore, params: Params, *, seed: int = 0) -> "SemanticReference"
      def percentile(self, raw: float) -> float
      size: int
  def semantic_score(owner_id: str, other_id: str, vectors: VectorStore, reference: SemanticReference) -> float | None
  def embed_pool(pool: Sequence[Profile], model: EmbeddingModel) -> dict[str, UserVectors]
  def save_vectors(vectors: Mapping[str, UserVectors], path: Path, *, model_name: str) -> None
  def load_vectors(path: Path) -> dict[str, UserVectors]               # 维度不一致时抛 VectorError
  ```
  命令行：`python -m matchmaker.matching.embed --pool <池子> --model <models.yaml 里的向量模型名> --out <路径>`

定义（PRD 9.2 第 3 步）：

- 原始相似度 = `cosine(owner.want_vec, other.self_vec)`。是"我想要的"对"对方是什么样"，方向不能反。
- 参考分布：池子里所有 `eligible` 的有序对（两个方向各算一次）中，双方都有向量的那些的原始相似度。数量超过 `params.semantic_reference_max_samples` 时，用 `seed` 抽样到这个数量。
- `percentile(raw)` = （参考值中小于 `raw` 的个数 + 0.5 × 等于 `raw` 的个数）÷ 参考值总数。参考分布为空时返回 0.5。
- `semantic_score`：`owner` 或 `other` 没有向量时返回 `None`。
- `embed_pool`：对每个用户把 `texts.self_description` 和 `texts.ideal_partner` 分别算向量；文字为空的用户不出现在结果里。按批调用 `model.embed`，每批不超过 64 条。
- 向量文件是 JSON：`{"model": 名字, "dim": 维度, "vectors": {用户 id: {"self": [...], "want": [...]}}}`。

- [ ] **Step 1: 写失败的测试**

```python
def test_cosine():
    assert cosine([1, 0], [1, 0]) == pytest.approx(1.0)
    assert cosine([1, 0], [0, 1]) == pytest.approx(0.0)
    assert cosine([0, 0], [1, 0]) == 0.0

def test_percentile():
    ref = SemanticReference([0.1, 0.2, 0.3, 0.4])
    assert ref.percentile(0.25) == 0.5
    assert ref.percentile(0.4) == pytest.approx(0.875)
    assert ref.percentile(0.05) == 0.0
    assert SemanticReference([]).percentile(0.3) == 0.5

def test_reference_uses_want_against_self_in_both_directions(): ...
    # 一男一女，四个向量互不相同：参考分布恰好是 {cos(m.want, w.self), cos(w.want, m.self)}

def test_reference_skips_ineligible_and_missing(): ...      # 同性、已暂停、没有向量的都不进参考分布
def test_reference_sampling_is_deterministic(): ...         # max_samples=10：size == 10；同 seed 同结果
def test_semantic_score_none_when_vector_missing(): ...
def test_embed_pool_with_fake_model_and_roundtrip(tmp_path): ...   # 文字为空的用户被跳过；存取后相等
def test_load_vectors_rejects_mixed_dimensions(tmp_path): ...
def test_embed_cli_writes_file(tmp_path): ...               # 用 fake 向量模型
```

- [ ] **Step 2: 运行，确认失败**　`.venv/bin/pytest tests/test_matching_semantic.py -v`
- [ ] **Step 3: 实现**
- [ ] **Step 4: 运行，确认通过**
- [ ] **Step 5: 提交**　`git add -A && git commit -m "feat: 文本向量、全池参考分布和语义分"`

---

### Task 3: 匹配上下文、排除规则、开始匹配的门槛

**Files:**
- Create: `src/matchmaker/matching/context.py`
- Test: `tests/test_matching_context.py`

**Interfaces:**
- Produces:
  ```python
  @dataclass(frozen=True)
  class PairHistory: times_paired: int; last_ended: date | None
  @dataclass(frozen=True)
  class MatchContext:
      active_counts: Mapping[str, int] = field(default_factory=dict)        # 每人进行中的配对数
      active_pairs: frozenset[tuple[str, str]] = frozenset()                 # 进行中的配对，id 小的在前
      blocked: frozenset[tuple[str, str]] = frozenset()                      # 任一方拉黑或举报过，id 小的在前
      history: Mapping[tuple[str, str], PairHistory] = field(default_factory=dict)
      reliability: Mapping[str, float] = field(default_factory=dict)         # 缺省为 params.reliability_initial
      waiting_days: Mapping[str, int] = field(default_factory=dict)          # 缺省为 0
  ExclusionReason = Literal["not_in_pool", "same_gender", "no_capacity", "already_active",
                            "blocked", "cooldown", "max_pairings"]
  def exclusion_reason(a: Profile, b: Profile, ctx: MatchContext, params: Params, as_of: date) -> ExclusionReason | None
  def free_slots(user_id: str, ctx: MatchContext, params: Params) -> int
  def reliability_of(user_id: str, ctx: MatchContext, params: Params) -> float
  def wait_bonus(user_id: str, ctx: MatchContext, params: Params) -> float
  def pool_ready(pool: Sequence[Profile], params: Params) -> bool
  ```

规则（PRD 9.2 第 0 步、9.1）。`exclusion_reason` 按下表从上到下检查，返回第一个命中的原因：

| 原因 | 条件 |
|---|---|
| `not_in_pool` | 任一方 `status != "in_pool"` |
| `same_gender` | 不是一男一女（性别未知也算） |
| `already_active` | 这一对在 `active_pairs` 里 |
| `blocked` | 这一对在 `blocked` 里 |
| `max_pairings` | `history` 里这一对的 `times_paired ≥ params.max_pairings_per_pair` |
| `cooldown` | `last_ended` 不为空，且 `as_of − last_ended < params.rematch_cooldown_days` 天 |
| `no_capacity` | 任一方 `free_slots ≤ 0` |

- `free_slots` = `params.max_active_matches − active_counts.get(id, 0)`。
- `reliability_of` 把取值夹在 `[params.reliability_min, 1.0]` 之间。
- `wait_bonus` = `min(params.wait_bonus_cap, waiting_days × params.wait_bonus_per_day)`，天数为负时按 0。
- `pool_ready`：`in_pool` 且性别已知的男性、女性人数都不少于 `params.min_pool_per_gender`。

- [ ] **Step 1: 写失败的测试**

```python
@pytest.mark.parametrize("setup, expected", [
    ("default", None),
    ("b_paused", "not_in_pool"),
    ("both_female", "same_gender"),
    ("pair_active", "already_active"),
    ("pair_blocked", "blocked"),
    ("paired_twice", "max_pairings"),
    ("ended_29_days_ago", "cooldown"),
    ("ended_30_days_ago", None),
    ("a_has_3_active", "no_capacity"),
    ("paused_and_blocked", "not_in_pool"),          # 多个原因同时成立时取表中靠前的
])
def test_exclusion_reason(setup, expected): ...

def test_context_with_unknown_users_is_ignored(): ...     # history、blocked 里有池子外的 id，不影响结果，不报错
def test_wait_bonus_and_reliability_clamped():
    p = Params(); ctx = MatchContext(waiting_days={"a": 20, "b": 3, "c": -4}, reliability={"a": 0.2, "b": 1.7})
    assert (wait_bonus("a", ctx, p), wait_bonus("b", ctx, p), wait_bonus("c", ctx, p)) == (0.1, pytest.approx(0.03), 0.0)
    assert (reliability_of("a", ctx, p), reliability_of("b", ctx, p), reliability_of("z", ctx, p)) == (0.5, 1.0, 1.0)
def test_pool_ready(): ...                                # 男 100 女 99 → False；各 100 → True；已暂停的不计
```

- [ ] **Step 2: 运行，确认失败**　`.venv/bin/pytest tests/test_matching_context.py -v`
- [ ] **Step 3: 实现**
- [ ] **Step 4: 运行，确认通过**
- [ ] **Step 5: 提交**　`git add -A && git commit -m "feat: 匹配上下文、排除规则和开始匹配的门槛"`

---

### Task 4: 匹配引擎

**Files:**
- Create: `src/matchmaker/matching/engine.py`
- Test: `tests/test_matching_engine.py`

**Interfaces:**
- Consumes: Task 1 到 3 的全部；`hard_filter`、`split_valid`、`ordered_pair`、`ScoredPair`、`Matcher`
- Produces:
  ```python
  @dataclass(frozen=True)
  class MatchCandidate:
      a_id: str; b_id: str                               # a_id < b_id
      mutual: float; a_to_b: float; b_to_a: float
      structural: tuple[float, float]                    # (a→b, b→a)
      semantic: tuple[float | None, float | None]
      filter: PairResult                                 # 逐条偏好的判断明细（PRD 9.4），方向与 a、b 对应
      pending: Mapping[str, tuple[str, ...]]             # 用户 id → 需要去问这个用户的字段
      llm_score: float | None = None
      ranking: float | None = None                       # 排序分，只在分配结果里有值
      def as_scored_pair(self) -> ScoredPair
  class MatchEngine:                                     # 实现 Matcher 协议
      name: str                                          # "engine-A"：没有向量；"engine-B"：有向量；"engine-C"：有向量且精排生效
      def __init__(self, dictionary: FieldDictionary, params: Params, *, vectors: VectorStore | None = None,
                   context: MatchContext | None = None, reranker: "Reranker | None" = None, reference_seed: int = 0)
      def candidates(self, pool: Sequence[Profile], as_of: date) -> list[MatchCandidate]          # 第 0 到 6 步
      def assign_candidates(self, pool: Sequence[Profile], as_of: date) -> list[MatchCandidate]   # 第 7 步
      def score_pairs(self, pool: Sequence[Profile], as_of: date) -> list[ScoredPair]
      def assign(self, pool: Sequence[Profile], as_of: date) -> list[ScoredPair]
  ```

流程：

1. `split_valid` 去掉格式不合法的档案。
2. 对剩下的每一对：`exclusion_reason` 不为空则跳过；`hard_filter` 不通过则跳过。
3. 算两个方向的结构分和语义分（没给 `vectors` 时语义分都是 `None`），再算方向分和双向分。
4. `pending[b_id] = filter.a_to_b.pending_fields`（a 的条件里需要问 b 的字段），`pending[a_id]` 同理。
5. 给了 `reranker` 且 `params.llm_rerank_enabled` 为真时，调用 Task 5 的 `apply_rerank`。本任务先留出这个调用点，Task 5 接上。
6. `candidates` 返回的列表按 `(a_id, b_id)` 排序，不按阈值过滤。
7. `assign_candidates`（PRD 9.2 第 7 步）：
   - `pool_ready` 为假时返回空列表。
   - 去掉 `mutual < params.min_mutual_score` 的。
   - `ranking = mutual × min(双方可靠度) + max(双方等待加成)`。
   - 按 `(−ranking, a_id, b_id)` 排序后依次处理，双方剩余名额（`free_slots` 减去本轮已分到的）都大于 0 才成立。
8. `score_pairs` 和 `assign` 把上面两个结果转成 `ScoredPair`。

- [ ] **Step 1: 写失败的测试**

```python
def test_engine_never_violates_hard_conditions_on_all_pools():
    for name in ("loose", "tight", "launch"):
        pool = load_pool(POOLS_DIR / f"{name}.json"); e = MatchEngine(D, Params())
        assert hard_violations(e.score_pairs(pool, AS_OF), pool, D, AS_OF) == 0
        assert hard_violations(e.assign(pool, AS_OF), pool, D, AS_OF) == 0

def test_candidate_scores_match_hand_calculation(): ...
    # 一男一女，各一条软偏好，给定向量：逐项断言 structural、semantic、a_to_b、b_to_a、mutual
def test_pending_lists_who_must_be_asked(): ...
    # 女方硬条件 accepts_pets == True，男方没填 → pending == {男方 id: ("accepts_pets",), 女方 id: ()}
def test_without_vectors_semantic_is_none_and_name_is_A(): ...
def test_user_without_vector_is_still_matched(): ...      # 只有一方有向量：两个方向的语义分都是 None，配对仍在
def test_invalid_profile_is_excluded(): ...
def test_excluded_pairs_do_not_appear(): ...              # active_pairs、blocked、cooldown 各一例
def test_threshold_applies_to_unadjusted_mutual(): ...
    # mutual 0.65、可靠度 0.5：仍被分配（ranking 0.325）；mutual 0.55、可靠度 1.0：不分配
def test_ranking_orders_assignment():
    # 名额只剩 1 的用户有两个候选：mutual 0.8 但对方可靠度 0.5（ranking 0.4），mutual 0.7 可靠度 1.0（ranking 0.7）→ 选后者
def test_wait_bonus_uses_max_of_both(): ...               # mutual 0.8、可靠度 1.0、等待 (0, 20 天) → ranking == 0.9
def test_capacity_counts_existing_active_matches(): ...   # active_counts 为 2 的用户本轮最多再得 1 个
def test_assign_empty_when_pool_not_ready(): ...          # min_pool_per_gender 默认 100，小池子 → []；candidates 仍有结果
def test_deterministic_and_order_independent():
    pool = load_pool(POOLS_DIR / "launch.json"); e = MatchEngine(D, Params(), vectors=FAKE_VECTORS)
    assert e.assign_candidates(pool, AS_OF) == e.assign_candidates(list(reversed(pool)), AS_OF)
def test_implements_matcher_protocol_with_bench_run(): ...   # bench.matching.run(pool, engine, {}, D, AS_OF) 能跑出报告
```

- [ ] **Step 2: 运行，确认失败**　`.venv/bin/pytest tests/test_matching_engine.py -v`
- [ ] **Step 3: 实现**
- [ ] **Step 4: 运行全部测试，确认通过**
- [ ] **Step 5: 提交**　`git add -A && git commit -m "feat: 匹配引擎"`

---

### Task 5: LLM 精排（默认关闭）

**Files:**
- Create: `src/matchmaker/matching/rerank.py`, `src/matchmaker/prompts/rerank.md`
- Modify: `src/matchmaker/matching/engine.py`
- Test: `tests/test_matching_rerank.py`

**Interfaces:**
- Consumes: `MatchCandidate`、`ChatModel`、`chat_json`、`render_card`（`matchmaker.bench.matching.labels`）
- Produces:
  ```python
  class Reranker(Protocol):
      def score(self, a: Profile, b: Profile) -> float | None              # 0 到 1；失败返回 None
  class LLMReranker:
      def __init__(self, model: ChatModel, dictionary: FieldDictionary, as_of: date)
  def select_for_rerank(cands: Sequence[MatchCandidate], top_k: int) -> set[tuple[str, str]]
  def apply_rerank(cands: Sequence[MatchCandidate], profiles: Mapping[str, Profile],
                   reranker: Reranker, params: Params) -> list[MatchCandidate]
  ```

定义（PRD 9.2 第 6 步）：

- `select_for_rerank`：对每个用户，取其参与的候选配对中按 `(−mutual, 对方 id)` 排前 `top_k` 的；返回所有用户所选配对的并集。
- `apply_rerank`：对选中的每一对调用一次 `reranker.score`。返回值在 0 到 1 之间时，`llm_score` 设为该值，`mutual = (1 − beta) × 原 mutual + beta × llm_score`；返回 `None`、越界或抛异常时，这一对保持原样。没被选中的保持原样。返回的列表与输入的配对集合和顺序相同。
- `LLMReranker.score`：把两个人的档案用 `render_card` 写成中文卡片交给模型，要求输出 `{"score": 0 到 1 的数, "reason": 一句话}`，用 `chat_json` 解析。提示词要点：两人已互相满足硬条件，不要重复检查；判断的是"如果你是红娘，会不会介绍这两个人认识"；要同时看双方的意愿，一方很合适而另一方勉强的给低分。
- 引擎里：`reranker` 不为空且 `params.llm_rerank_enabled` 为真时调用，`name` 变为 `engine-C`。

- [ ] **Step 1: 写失败的测试**

```python
def test_select_takes_union_of_each_users_top_k(): ...     # 3 男 3 女全连通，top_k=1：手工列出期望集合
def test_apply_blends_selected_pairs():
    # 原 mutual 0.6，reranker 返回 1.0，beta 0.5 → 0.8，llm_score == 1.0；未选中的不变
def test_failures_keep_original_and_set_is_unchanged():
    # reranker 依次返回 None、1.7、抛异常、0.4：前三对不变，第四对混合；输出的 (a_id, b_id) 序列与输入相同
def test_llm_reranker_parses_score(): ...                  # FakeChatModel 返回 {"score": 0.7, "reason": "..."} → 0.7
def test_llm_reranker_returns_none_on_garbage(): ...       # 三次乱码 → None
def test_prompt_contains_both_cards_and_no_traits(): ...   # 发给模型的内容里有两人的昵称，没有"隐藏""trait"
def test_engine_ignores_reranker_when_disabled(): ...      # llm_rerank_enabled=False：reranker 一次都不被调用，name 为 engine-B
def test_engine_c_keeps_hard_filter_and_candidate_set(): ...
    # 开启后 candidates 的配对集合与关闭时相同，hard_violations 为 0
```

- [ ] **Step 2: 运行，确认失败**　`.venv/bin/pytest tests/test_matching_rerank.py -v`
- [ ] **Step 3: 实现**
- [ ] **Step 4: 运行全部测试，确认通过**
- [ ] **Step 5: 提交**　`git add -A && git commit -m "feat: 可开关的 LLM 精排"`

---

### Task 6: 重新校验进行中的配对、池子反馈

**Files:**
- Create: `src/matchmaker/matching/revalidate.py`, `src/matchmaker/matching/pool_feedback.py`
- Test: `tests/test_matching_revalidate.py`

**Interfaces:**
- Produces:
  ```python
  Stage = Literal["before_shown", "deciding", "after_mutual_yes"]
  Action = Literal["keep", "end_silently", "end_not_matched"]
  def revalidate(a: Profile, b: Profile, stage: Stage, dictionary: FieldDictionary, as_of: date) -> Action
  def compatible_count(user: Profile, pool: Sequence[Profile], dictionary: FieldDictionary, as_of: date) -> int
  def pool_is_small(count: int, params: Params) -> bool
  ```

- `revalidate`（PRD 9.6）：任一方档案格式不合法，或 `hard_filter` 不通过时，`before_shown` → `end_silently`，`deciding` → `end_not_matched`，`after_mutual_yes` → `keep`。其余情况都是 `keep`。
- `compatible_count`（PRD 8.5）：池子里与 `user` 一男一女、状态为 `in_pool`、格式合法、且双向通过硬条件的人数。不看名额、历史和拉黑。`user` 本人不必在池子里，也不要求 `user` 已入池（确认轮时用户还没入池）。
- `pool_is_small` = `count < params.pool_small_threshold`。

- [ ] **Step 1: 写失败的测试**

```python
@pytest.mark.parametrize("stage, now_fails, expected", [
    ("before_shown", False, "keep"), ("before_shown", True, "end_silently"),
    ("deciding", True, "end_not_matched"), ("after_mutual_yes", True, "keep"),
])
def test_revalidate(stage, now_fails, expected): ...
    # now_fails：女方硬条件 accepts_pets == True，男方事实从未知改成 False
def test_revalidate_invalid_profile_counts_as_failing(): ...
def test_compatible_count():
    # 池子：3 个双向通过的男性、1 个不满足女方硬条件的、1 个女方不满足其硬条件的、1 个已暂停的、1 个女性 → 3
def test_compatible_count_for_onboarding_user(): ...       # user.status == "onboarding" 也能算
def test_pool_is_small(): assert pool_is_small(9, Params()) and not pool_is_small(10, Params())
```

- [ ] **Step 2: 运行，确认失败**
- [ ] **Step 3: 实现**
- [ ] **Step 4: 运行，确认通过**
- [ ] **Step 5: 提交**　`git add -A && git commit -m "feat: 进行中配对的重新校验和池子反馈"`

---

### Task 7: 接入 benchmark、诊断指标、调参工具

**Files:**
- Modify: `src/matchmaker/bench/matching/__init__.py`, `src/matchmaker/bench/matching/__main__.py`
- Create: `src/matchmaker/bench/matching/diagnostics.py`, `src/matchmaker/bench/matching/tune.py`, `src/matchmaker/matching/README.md`
- Test: `tests/test_matching_bench_engine.py`

**Interfaces:**
- Consumes: `MatchEngine`、`load_vectors`、`load_traits`、`traits_path_for`、`LLMReranker`、`get_chat_model`
- Produces:
  ```python
  def trait_vectors(traits: Mapping[str, Traits]) -> dict[str, UserVectors]
      # 把隐藏特征直接当向量：self_vec 取 "self"，want_vec 取 "wanted"，维度按名称排序。只用于诊断。
  def trait_compatibility(a_id: str, b_id: str, traits: Mapping[str, Traits]) -> float
      # sqrt(max(0, cos(a.wanted, b.self)) × max(0, cos(b.wanted, a.self)))
  def pearson(xs: Sequence[float], ys: Sequence[float]) -> float | None      # 少于 3 个点或方差为 0 时为 None
  def trait_agreement(scored: Sequence[ScoredPair], traits: Mapping[str, Traits]) -> float | None
      # 所有打分配对的 mutual 与 trait_compatibility 的相关系数

  @dataclass(frozen=True)
  class TuningRow: pool: str; alpha: float; min_mutual_score: float; metrics: dict[str, float | None]
  def grid(pools: Mapping[str, Sequence[Profile]], vectors: Mapping[str, VectorStore], labels: Mapping[str, Labels],
           dictionary: FieldDictionary, base: Params, as_of: date, *, alphas: Sequence[float],
           thresholds: Sequence[float]) -> list[TuningRow]
  ```
  评测命令行新增：`--matcher {baseline,engine}`；`--vectors {none,fake,traits,<向量文件路径>}`（只对 `engine` 有效，默认 `none`）；`--rerank-model <models.yaml 里的名字>`（给出时打开精排）。
  调参命令行：`python -m matchmaker.bench.matching.tune --pools-dir benchmarks/matching/pools --vectors {fake,traits,<目录>} --labels benchmarks/matching/label_sheet.csv --as-of 2026-12-06 --out reports/tuning.json`，同时在标准输出打印中文表格。默认 `alphas = 0.5, 0.6, …, 1.0`，`thresholds = 0.40, 0.45, …, 0.80`。

- `--vectors traits` 读取池子旁边的 `<池名>.traits.json`。这是语义分的"上限参照"：向量就是真实的性格特征。它和真实向量模型的差距，说明文字向量丢了多少信息。
- `--vectors fake` 用 `FakeEmbeddingModel` 现算，语义分等于噪声，只用来检查流程。
- `run` 的报告新增：`trait_agreement`（池子旁边有特征文件时计算，否则为 `None`）、`mean_mutual`、`pairs_above_threshold`（`mutual ≥ min_mutual_score` 的配对数）。中文报告里对应"分数与性格契合度的相关性""平均双向分""达到最低阈值的配对数"。
- `grid` 的每一行跑一次 `run`，`metrics` 取报告里的全部指标。标注表只对与之匹配的池子生效，其余池子的两个标注指标为 `None`。
- `matching/README.md` 用中文写明：怎么给池子算向量；怎么分别评测方案 A、B、C；怎么跑调参；每个指标怎么读；`traits` 向量只是诊断用，不能用于真实匹配。

- [ ] **Step 1: 写失败的测试**

```python
def test_pearson():
    assert pearson([1, 2, 3], [2, 4, 6]) == pytest.approx(1.0)
    assert pearson([1, 2, 3], [3, 2, 1]) == pytest.approx(-1.0)
    assert pearson([1, 2], [1, 2]) is None and pearson([1, 1, 1], [1, 2, 3]) is None

def test_trait_compatibility_is_symmetric_and_bounded(): ...
def test_trait_vectors_beat_fake_vectors_on_agreement():
    pool = load_pool(POOLS_DIR / "tight.json"); traits = load_traits(POOLS_DIR / "tight.traits.json")
    only_semantic = Params(alpha=0.0, unknown_hard_penalty=0.0)     # 只看语义分，排除结构分和未知惩罚的干扰
    oracle = MatchEngine(D, only_semantic, vectors=trait_vectors(traits))
    fake = MatchEngine(D, only_semantic, vectors=embed_pool(pool, FakeEmbeddingModel()))
    a = trait_agreement(oracle.score_pairs(pool, AS_OF), traits)
    b = trait_agreement(fake.score_pairs(pool, AS_OF), traits)
    assert a > 0.5 and a > b + 0.3

def test_report_has_new_metrics_for_engine_and_baseline(): ...   # 两种匹配器都有三个新指标，不报错
def test_cli_engine_with_each_vectors_option(tmp_path, capsys): ...   # none、fake、traits、向量文件，各跑一次 launch 池
def test_cli_rerank_model_enables_variant_c(tmp_path): ...       # 用 fake 聊天模型，报告里 matcher 为 engine-C
def test_grid_shape_and_determinism(): ...                       # 2 个池子 × 2 个 alpha × 2 个阈值 → 8 行；两次结果相同
def test_grid_labels_only_apply_to_matching_pool(): ...
def test_tune_cli_writes_json_and_prints_table(tmp_path, capsys): ...
```

- [ ] **Step 2: 运行，确认失败**　`.venv/bin/pytest tests/test_matching_bench_engine.py -v`
- [ ] **Step 3: 实现**
- [ ] **Step 4: 运行全部测试，确认通过**
- [ ] **Step 5: 阶段验收：三种池子、三种向量来源都能出分数**

```bash
.venv/bin/pytest -q
for p in loose tight launch; do for v in none fake traits; do .venv/bin/python -m matchmaker.bench.matching --matcher engine --vectors $v --pool benchmarks/matching/pools/$p.json --labels benchmarks/matching/label_sheet.csv --as-of 2026-12-06 --out reports/engine-$p-$v.json; done; done
.venv/bin/python -m matchmaker.bench.matching.tune --pools-dir benchmarks/matching/pools --vectors traits --labels benchmarks/matching/label_sheet.csv --as-of 2026-12-06 --out reports/tuning.json
```

Expected: 全部测试通过；9 份报告的硬条件违反数都是 0；`traits` 的"分数与性格契合度的相关性"明显高于 `fake`；调参表格打印出 3 个池子 × 6 个 alpha × 9 个阈值共 162 行。标注表还没有人工标注时，两个标注指标显示"未标注"，这是预期的。

- [ ] **Step 6: 提交**　`git add -A && git commit -m "feat: 匹配引擎接入 benchmark，新增诊断指标和调参工具"`

---

## 本阶段不做

- 用真实的向量模型算向量、用人工标注最终确定 `alpha` 和最低阈值、决定是否打开精排。这三件事需要 API 密钥和人工标注，工具在本阶段做好，由设计方在条件具备后运行并决定。
- 把配对、历史、可靠度存进数据库，定时任务（阶段三）。
- 可靠度的增减逻辑（阶段三，随配对状态流转一起做）。本阶段只读取可靠度。
