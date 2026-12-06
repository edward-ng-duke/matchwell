# 阶段一：核心基础（档案格式、规则判断、虚拟用户、两套 benchmark）Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 做出一个纯 Python 库：字段字典、档案数据模型、三值硬条件判断（含条件规则）、可替换的模型接入层、虚拟用户生成器，以及能跑出分数的提取 benchmark 和匹配 benchmark。

**Architecture:** 一个包 `matchmaker`，全部在内存里对 `Profile` 对象计算，本阶段没有数据库、没有网页、没有向量。benchmark 通过 `Extractor` 和 `Matcher` 两个协议接入被测对象，本阶段各带一个基线实现，阶段二的正式实现直接替换进来。

**Tech Stack:** Python 3.12、pydantic v2、PyYAML、openai SDK（只用它的 OpenAI 兼容接口去连国产模型）、pytest。

**Spec:** `docs/2026-12-06-dating-app-prd.md`（本计划实现其第 7 节、9.2 第 1 步、9.5、13.1、13.2、14.5，以及 15.3 的阶段一）

本计划是五份计划中的第一份。后续四份（2a 匹配算法、2b 对话与提取 agent、3 互聊与网页、4 上线准备）在前一份落地后再写，因为它们依赖这里定下的真实接口。

## Global Constraints

- Python ≥ 3.12。依赖只有 `pydantic>=2`、`pyyaml`、`openai`、`pytest`，不加其他库。
- 代码里的标识符用英文；面向用户的文字、文档、benchmark 用例内容用中文。
- **确定性**：任何函数不得调用 `date.today()`、`datetime.now()` 或未设种子的随机数。日期由参数 `as_of: date` 传入，随机由 `seed: int` 传入。同样输入必须得到同样输出。
- `matchmaker/evaluate.py` 及其调用链不得调用任何 LLM。
- PRD 14.5 的所有数值只能从 `Params` 读取，代码里不写死。
- 测试不访问网络。真实模型只在命令行手动运行时使用。
- 密钥只从环境变量读取，不写进仓库的任何文件。
- 只有 `confirmed=True` 的偏好和规则参与判断；`confirmed=False` 的事实按"未知"处理。
- 年龄 = `as_of.year - birth_year`。用户必须满 18 岁。
- 项目目录目前不是 git 仓库，Task 1 负责 `git init`。只在本地提交，不推送。

## Review Focus

以下五种情况 PRD 没有明说，但真实使用时一定会遇到。每条的测试已加到对应任务里。

1. **对派生字段 `age` 提条件，而对方的 `birth_year` 是拒绝回答或未知**：应分别得到"不满足"和"未知"，不能抛异常。（Task 3）
2. **LLM 提取出的值类型不对**（数字写成字符串 `"30"`、`between` 上下界写反、选项不在字典里）：`validate_profile` 报出明确错误，`eval_condition` 不崩溃。（Task 2、Task 3）
3. **规则指向不存在或未确认的偏好**：前者是校验错误，后者整条规则被忽略。（Task 2、Task 4）
4. **池子为空、只有一种性别、或没有人通过硬条件**：匹配 benchmark 的每个指标都返回有定义的值（覆盖率 0、集中度 0），不出现除以零。（Task 9）
5. **模型返回的不是合法 JSON**（带 Markdown 代码围栏、前后有多余文字、彻底乱码）：先去围栏并重试，仍失败则这个用例记为提取失败并继续跑其余用例。（Task 5、Task 7）

---

## File Structure

```
pyproject.toml
README.md                           # 怎么装、怎么跑两个 benchmark
config/
  field_dictionary.yaml             # 字段字典（Task 1）
  params.yaml                       # PRD 14.5 的参数（Task 5）
  models.yaml                       # 模型提供方配置（Task 5）
  synth.yaml                        # 虚拟用户的分布（Task 6）
src/matchmaker/
  dictionary.py                     # 读取和校验字段字典
  profile.py                        # Profile 及其组成部分、校验、入池门槛
  evaluate.py                       # 三值判断、条件规则、硬条件双向过滤
  params.py                         # Params
  llm/base.py                       # ChatModel / EmbeddingModel 协议、chat_json
  llm/openai_compat.py              # OpenAI 兼容接口的实现
  llm/fake.py                       # 测试用的假模型
  llm/registry.py                   # 按名字从 models.yaml 取模型
  synth/generator.py                # 虚拟用户生成
  synth/__main__.py                 # 命令行
  bench/extraction/cases.py         # 用例格式和读取
  bench/extraction/scoring.py       # 提取结果与标准答案比对
  bench/extraction/extractors.py    # Extractor 协议、基线实现
  bench/extraction/__main__.py      # 命令行
  bench/matching/metrics.py         # 匹配指标
  bench/matching/labels.py          # 标注表导出与读取
  bench/matching/matchers.py        # Matcher 协议、基线实现
  bench/matching/__main__.py        # 命令行
  prompts/baseline_extract.md       # 基线提取的提示词
benchmarks/
  extraction/cases/*.yaml           # 60 个用例（Task 8）
  matching/pool.json                # 400 个虚拟用户（Task 9）
  matching/label_sheet.csv          # 待人工标注（Task 9）
tests/
  factories.py                      # make_profile 等测试工具
  test_*.py
```

---

### Task 1: 项目骨架和字段字典

**Files:**
- Create: `pyproject.toml`, `README.md`, `.gitignore`, `config/field_dictionary.yaml`, `src/matchmaker/__init__.py`, `src/matchmaker/dictionary.py`
- Test: `tests/test_dictionary.py`

**Interfaces:**
- Produces:
  ```python
  class FieldType(str, Enum): NUMBER="number"; ORDERED_ENUM="ordered_enum"; ENUM="enum"; BOOL="bool"; TAGS="tags"; DISTRICT="district"; TEXT="text"
  class Visibility(str, Enum): SAYABLE="sayable"; MATCH_ONLY="match_only"; ASK_FIRST="ask_first"
  class FieldDef(BaseModel):
      key: str; label: str; type: FieldType
      options: list[str] | None = None
      min: float | None = None; max: float | None = None
      tolerance: float | None = None          # 绝对容差
      tolerance_ratio: float | None = None    # 相对容差
      default_visibility: Visibility = Visibility.SAYABLE
      required_for_pool: bool = False
      ask_at_intake: bool = False             # 会问，可以不答
      derived_from: str | None = None
  class FieldDictionary:
      fields: dict[str, FieldDef]
      def get(self, key: str) -> FieldDef     # 不存在时抛 UnknownFieldError
      def option_rank(self, key: str, option: str) -> int   # ordered_enum 的序号
  def load_dictionary(path: Path = DEFAULT_DICTIONARY_PATH) -> FieldDictionary
  ```

- [ ] **Step 1: 建项目骨架并初始化仓库**

`pyproject.toml` 使用 `src` 布局，包名 `matchmaker`，声明 Global Constraints 里的依赖，pytest 的 `testpaths = ["tests"]`。`.gitignore` 包含 `.venv/`、`__pycache__/`、`reports/`、`.env`。运行 `git init`。

- [ ] **Step 2: 写 `config/field_dictionary.yaml`**

顶层 `version: 1` 和 `fields:`。字段和取值如下（未注明可见性的都是 `sayable`）：

| key | type | 取值或范围 | 其他 |
|---|---|---|---|
| `nickname` | text | | required_for_pool |
| `gender` | enum | `male`, `female` | required_for_pool |
| `birth_year` | number | 1940 到 2008 | required_for_pool |
| `age` | number | | derived_from: birth_year；tolerance: 5 |
| `height_cm` | number | 130 到 220 | required_for_pool；tolerance: 5 |
| `weight_kg` | number | 30 到 200 | ask_at_intake；tolerance: 5 |
| `education` | ordered_enum | `high_school_or_below`, `associate`, `bachelor`, `master`, `doctorate` | required_for_pool |
| `occupation` | text | | required_for_pool |
| `industry` | enum | `internet_tech`, `finance`, `education`, `healthcare`, `government_public`, `manufacturing`, `legal`, `media_creative`, `consulting`, `real_estate_construction`, `retail_service`, `self_employed`, `student`, `other` | required_for_pool |
| `income_wan` | number | 0 到 100000 | ask_at_intake；tolerance_ratio: 0.3 |
| `assets_wan` | number | 0 到 10000000 | ask_at_intake；tolerance_ratio: 0.3 |
| `district` | district | `huangpu`, `xuhui`, `changning`, `jingan`, `putuo`, `hongkou`, `yangpu`, `minhang`, `baoshan`, `jiading`, `pudong`, `jinshan`, `songjiang`, `qingpu`, `fengxian`, `chongming` | required_for_pool |
| `hometown` | enum | 34 个省级行政区，键为小写无声调无空格的拼音（如 `beijing`、`neimenggu`、`xianggang`），外加 `overseas` | |
| `marital_status` | enum | `never_married`, `divorced`, `widowed` | required_for_pool |
| `has_children` | bool | | required_for_pool |
| `wants_children` | enum | `yes`, `no`, `open` | |
| `relationship_goal` | enum | `open_to_meet`, `long_term`, `marriage` | required_for_pool |
| `has_pet`, `accepts_pets`, `has_property`, `has_car` | bool | | |
| `smoking` | ordered_enum | `never`, `occasionally`, `regularly` | |
| `drinking` | ordered_enum | `never`, `socially`, `regularly` | |
| `hukou` | enum | `shanghai`, `other` | |
| `religion` | enum | `none`, `buddhism`, `christianity`, `islam`, `taoism`, `other` | default_visibility: ask_first |
| `interests` | tags | `hiking`, `running`, `gym`, `yoga`, `swimming`, `ball_sports`, `cycling`, `travel`, `photography`, `cooking`, `baking`, `coffee`, `wine_tasting`, `reading`, `movies`, `music`, `concerts`, `museums`, `board_games`, `video_games`, `pets`, `camping`, `dancing`, `crafts`, `investing`, `volunteering` | |
| `sleep_schedule` | enum | `early`, `normal`, `late` | |
| `exercise` | ordered_enum | `rarely`, `sometimes`, `often` | |

每个字段都要有中文 `label`。照片、手机号、微信号是账号数据，不进字段字典。

- [ ] **Step 3: 写失败的测试 `tests/test_dictionary.py`**

```python
def test_loads_default_dictionary():
    d = load_dictionary()
    assert d.get("education").type is FieldType.ORDERED_ENUM
    assert d.get("religion").default_visibility is Visibility.ASK_FIRST
    assert d.get("age").derived_from == "birth_year"
    assert len(d.get("district").options) == 16
    assert len(d.get("hometown").options) == 35

def test_required_and_ask_at_intake_sets():
    d = load_dictionary()
    required = {k for k, f in d.fields.items() if f.required_for_pool}
    assert required == {"nickname", "gender", "birth_year", "height_cm", "education", "occupation",
                        "industry", "district", "marital_status", "has_children", "relationship_goal"}
    assert {k for k, f in d.fields.items() if f.ask_at_intake} == {"weight_kg", "income_wan", "assets_wan"}

def test_option_rank_orders_education():
    d = load_dictionary()
    assert d.option_rank("education", "master") > d.option_rank("education", "bachelor")

def test_unknown_field_raises():
    with pytest.raises(UnknownFieldError):
        load_dictionary().get("shoe_size")

def test_rejects_malformed_dictionary(tmp_path):
    # enum 没有 options、derived_from 指向不存在的字段、同时给了 tolerance 和 tolerance_ratio：各自抛 DictionaryError
```

- [ ] **Step 4: 运行，确认失败**

Run: `pytest tests/test_dictionary.py -v`　Expected: FAIL（模块不存在）

- [ ] **Step 5: 实现 `dictionary.py`**

- [ ] **Step 6: 运行，确认通过**

Run: `pytest tests/test_dictionary.py -v`　Expected: PASS

- [ ] **Step 7: 提交**

```bash
git add -A && git commit -m "feat: 项目骨架和字段字典"
```

---

### Task 2: 档案数据模型、校验、入池门槛

**Files:**
- Create: `src/matchmaker/profile.py`, `tests/factories.py`
- Test: `tests/test_profile.py`

**Interfaces:**
- Consumes: `FieldDictionary`, `FieldType`, `Visibility`（Task 1）
- Produces:
  ```python
  class Op(str, Enum): EQ="=="; NE="!="; LE="<="; GE=">="; BETWEEN="between"; IN="in"; NOT_IN="not_in"; CONTAINS_ANY="contains_any"
  class Fact(BaseModel):
      value: Any | None = None
      status: Literal["known", "declined"] = "known"
      visibility: Visibility = Visibility.SAYABLE
      confirmed: bool = True
      verified: bool = False
  class Condition(BaseModel): field: str; op: Op; value: Any
  class Preference(Condition):
      id: str; strength: Literal["hard", "soft"]; weight: int | None = None   # soft 必填，1 到 5
      quote: str = ""; confirmed: bool = False
  class RuleEffect(BaseModel):
      target: str; action: Literal["waive", "replace", "downgrade"]
      value: Any | None = None; weight: int = 3
  class Rule(BaseModel): id: str; when: list[Condition]; then: RuleEffect; quote: str = ""; confirmed: bool = False
  class CustomCheck(BaseModel): id: str; question: str; quote: str = ""
  class ExtraFact(BaseModel): topic: str; answer: str; visibility: Visibility = Visibility.SAYABLE
  class Texts(BaseModel): self_description: str = ""; ideal_partner: str = ""
  class Profile(BaseModel):
      user_id: str; profile_version: int = 1
      status: Literal["onboarding", "in_pool", "paused", "deleted"] = "onboarding"
      facts: dict[str, Fact] = {}; extra_facts: list[ExtraFact] = []
      preferences: list[Preference] = []; rules: list[Rule] = []
      custom_checks: list[CustomCheck] = []; texts: Texts = Texts()
  def validate_profile(profile: Profile, dictionary: FieldDictionary, as_of: date) -> list[str]
  def pool_entry_gaps(profile: Profile, dictionary: FieldDictionary, photo_count: int) -> list[str]
  # tests/factories.py
  def make_profile(user_id="u1", facts: dict | None = None, preferences: list[dict] | None = None,
                   rules: list[dict] | None = None, **overrides) -> Profile
  ```
  `Profile` 的 JSON 形状必须和 PRD 7.4 的示例一致（`model_validate` 能直接读入该示例）。`make_profile` 生成一个通过校验且满足入池门槛的用户。默认事实只有入池必填项：女性、1996 年生、身高 165、学历 `bachelor`、区域 `xuhui`、未婚、无孩子、关系目标 `long_term`，其余必填项任意合法值；默认没有偏好和规则，两段文字非空。`facts` 里的裸值自动包成已知、已确认的 `Fact`，字典形式的值原样构造 `Fact`；传入的 `facts` 覆盖默认事实，`preferences` 和 `rules` 默认 `confirmed=True`。

类型与运算符的对应（`validate_profile` 据此检查）：

| 字段类型 | 允许的运算符 | value 的形状 |
|---|---|---|
| number | `==` `!=` `<=` `>=` `between` | 数字；`between` 为 `[低, 高]` 且低 ≤ 高 |
| ordered_enum | `==` `!=` `<=` `>=` `in` `not_in` | 选项；`in`/`not_in` 为选项列表 |
| enum、district | `==` `!=` `in` `not_in` | 同上 |
| bool | `==` `!=` | 布尔 |
| tags | `contains_any` | 选项列表 |
| text | 不能用于偏好或规则 | |

- [ ] **Step 1: 写失败的测试 `tests/test_profile.py`**

```python
AS_OF = date(2026, 12, 6)

def test_parses_prd_example():
    p = Profile.model_validate(PRD_7_4_EXAMPLE)      # 把 PRD 7.4 的 JSON 原样贴进测试文件
    assert p.facts["income_wan"].status == "declined"
    assert p.rules[0].then.action == "replace" and p.rules[0].then.value == 45
    assert validate_profile(p, D, AS_OF) == []

def test_default_factory_profile_is_valid_and_pool_ready():
    p = make_profile()
    assert validate_profile(p, D, AS_OF) == []
    assert pool_entry_gaps(p, D, photo_count=1) == []

@pytest.mark.parametrize("pref, fragment", [
    ({"field": "shoe_size", "op": "<=", "value": 40, "strength": "hard"}, "shoe_size"),
    ({"field": "has_pet", "op": ">=", "value": True, "strength": "hard"}, ">="),
    ({"field": "age", "op": "<=", "value": "30", "strength": "hard"}, "age"),
    ({"field": "age", "op": "between", "value": [35, 25], "strength": "hard"}, "between"),
    ({"field": "education", "op": ">=", "value": "phd", "strength": "hard"}, "phd"),
    ({"field": "height_cm", "op": ">=", "value": 175, "strength": "soft"}, "weight"),
    ({"field": "occupation", "op": "==", "value": "医生", "strength": "hard"}, "occupation"),
])
def test_invalid_preferences_are_reported(pref, fragment):
    errors = validate_profile(make_profile(preferences=[{"id": "px", **pref}]), D, AS_OF)
    assert len(errors) == 1 and fragment in errors[0]

def test_rule_target_must_exist():
    p = make_profile(rules=[{"id": "r1", "when": [{"field": "assets_wan", "op": ">=", "value": 1000}],
                             "then": {"target": "nope", "action": "waive"}}])
    assert any("nope" in e for e in validate_profile(p, D, AS_OF))

def test_replace_requires_value_and_fact_out_of_range():
    # then.action == "replace" 且 value 为 None → 报错
    # facts["height_cm"] = 300 → 报错；facts["district"] = "suzhou" → 报错

def test_under_18_is_reported():
    assert any("18" in e for e in validate_profile(make_profile(facts={"birth_year": 2010}), D, AS_OF))

def test_pool_entry_gaps():
    p = make_profile(preferences=[{"id": "p1", "field": "age", "op": "<=", "value": 30,
                                   "strength": "hard", "confirmed": False}])
    del p.facts["district"]; p.texts.self_description = ""
    gaps = pool_entry_gaps(p, D, photo_count=0)
    assert {"district", "p1", "self_description", "photos"} <= set(gaps)
```

`pool_entry_gaps` 的规则（PRD 8.3）：每个 `required_for_pool` 字段必须是已知且已确认；每条偏好和规则必须 `confirmed`；两段文字都非空；`photo_count ≥ 1`。返回缺口的标识（字段键、偏好或规则的 id、`self_description`、`ideal_partner`、`photos`）。

- [ ] **Step 2: 运行，确认失败**　`pytest tests/test_profile.py -v`
- [ ] **Step 3: 实现 `profile.py` 和 `tests/factories.py`**
- [ ] **Step 4: 运行，确认通过**　`pytest tests/test_profile.py -v`
- [ ] **Step 5: 提交**　`git add -A && git commit -m "feat: 档案数据模型、校验和入池门槛"`

---

### Task 3: 三值条件判断

**Files:**
- Create: `src/matchmaker/evaluate.py`
- Test: `tests/test_eval_condition.py`

**Interfaces:**
- Consumes: `Profile`, `Condition`, `Op`, `FieldDictionary`
- Produces:
  ```python
  class Tri(IntEnum): UNSAT = 0; UNKNOWN = 1; SAT = 2        # 数值越大越宽松
  @dataclass(frozen=True)
  class FactState: kind: Literal["known", "declined", "unknown"]; value: Any = None
  def fact_state(profile: Profile, field: str, dictionary: FieldDictionary, as_of: date) -> FactState
  def eval_condition(cond: Condition, other: Profile, dictionary: FieldDictionary, as_of: date) -> Tri
  ```

规则（PRD 9.2 第 1 步、7.4）：

- `fact_state`：档案里没有这条事实，或 `confirmed=False` → `unknown`；`status="declined"` → `declined`；否则 `known`。派生字段先取来源字段的状态，来源已知时再计算。
- `eval_condition`：`known` 按运算符比较；`declined` → `UNSAT`；`unknown` → `UNKNOWN`。
- 值的类型与字段不符时（例如拿字符串比数字）返回 `UNKNOWN`，不抛异常。

- [ ] **Step 1: 写失败的测试**

```python
def other(**facts): return make_profile(user_id="u2", facts={"gender": "male", **facts})
def c(field, op, value): return Condition(field=field, op=op, value=value)

@pytest.mark.parametrize("facts, cond, expected", [
    ({"birth_year": 1998}, c("age", "<=", 30), Tri.SAT),            # 28 岁
    ({"birth_year": 1990}, c("age", "<=", 30), Tri.UNSAT),          # 36 岁
    ({"birth_year": 1996}, c("age", "between", [28, 30]), Tri.SAT), # 边界含在内
    ({"education": "master"}, c("education", ">=", "bachelor"), Tri.SAT),
    ({"education": "associate"}, c("education", ">=", "bachelor"), Tri.UNSAT),
    ({"district": "xuhui"}, c("district", "in", ["xuhui", "jingan"]), Tri.SAT),
    ({"smoking": "regularly"}, c("smoking", "not_in", ["regularly"]), Tri.UNSAT),
    ({"accepts_pets": True}, c("accepts_pets", "==", True), Tri.SAT),
    ({"interests": ["hiking", "coffee"]}, c("interests", "contains_any", ["coffee", "yoga"]), Tri.SAT),
    ({"interests": ["hiking"]}, c("interests", "contains_any", ["coffee"]), Tri.UNSAT),
    ({"income_wan": {"status": "declined"}}, c("income_wan", ">=", 50), Tri.UNSAT),
    ({}, c("accepts_pets", "==", True), Tri.UNKNOWN),
    ({"has_pet": {"value": True, "confirmed": False}}, c("has_pet", "==", True), Tri.UNKNOWN),
    ({"birth_year": {"status": "declined"}}, c("age", "<=", 30), Tri.UNSAT),
    ({"height_cm": 178}, c("height_cm", ">=", "175"), Tri.UNKNOWN),  # 类型不符不崩溃
])
def test_eval_condition(facts, cond, expected):
    assert eval_condition(cond, other(**facts), D, AS_OF) is expected

def test_age_unknown_when_birth_year_missing():
    p = other(); del p.facts["birth_year"]
    assert eval_condition(c("age", "<=", 30), p, D, AS_OF) is Tri.UNKNOWN
```

- [ ] **Step 2: 运行，确认失败**　`pytest tests/test_eval_condition.py -v`
- [ ] **Step 3: 实现 `Tri`、`FactState`、`fact_state`、`eval_condition`**
- [ ] **Step 4: 运行，确认通过**
- [ ] **Step 5: 提交**　`git commit -am "feat: 三值条件判断"`

---

### Task 4: 条件规则和硬条件双向过滤

**Files:**
- Modify: `src/matchmaker/evaluate.py`
- Test: `tests/test_hard_filter.py`

**Interfaces:**
- Consumes: Task 3 的全部
- Produces:
  ```python
  @dataclass(frozen=True)
  class PrefResult:
      pref_id: str
      outcome: Tri                                   # 生效后的条件对对方的判断结果；waived 时为 SAT
      strength: Literal["hard", "soft", "waived"]    # 规则生效之后的强度
      condition: Condition                           # 规则生效之后的条件
      weight: int | None                             # 规则生效之后的软偏好权重
      applied_rule_id: str | None
      pending_fields: tuple[str, ...]                # 需要去问对方的字段，已排序去重
  @dataclass(frozen=True)
  class DirectionResult:
      passed: bool                                   # 没有任何最终强度为 hard 的偏好是 UNSAT
      results: tuple[PrefResult, ...]                # 所有已确认的偏好，按档案里的顺序
      pending_fields: tuple[str, ...]                # 所有偏好（硬和软）的 pending_fields 合并，已排序去重
      unknown_hard_count: int                        # 最终强度为 hard 且 outcome 为 UNKNOWN 的偏好数
  @dataclass(frozen=True)
  class PairResult: passed: bool; a_to_b: DirectionResult; b_to_a: DirectionResult
  def evaluate_direction(owner: Profile, other: Profile, dictionary: FieldDictionary, as_of: date) -> DirectionResult
  def hard_filter(a: Profile, b: Profile, dictionary: FieldDictionary, as_of: date) -> PairResult
  ```
  阶段 2a 的软偏好打分会读取 `PrefResult.condition`、`strength`、`weight`。

算法（PRD 9.2 第 1 步，签名和测试不能唯一确定，所以写明）：

对 `owner` 的每条已确认偏好 `p`：

每个候选结果有两个值：`outcome`（条件本身的判断结果）和**放行值**（强度不是 `hard` 时为 SAT，否则等于 `outcome`）。

1. 候选列表先放入"原样"：`outcome = eval_condition(p)`，强度、条件、权重不变，`applied_rule_id = None`，`outcome` 为 UNKNOWN 时待确认字段为该条件的字段。
2. 对每条已确认且 `then.target == p.id` 的规则 `r`，按 `r.id` 排序依次处理：
   - 触发值 = `when` 里各条件的最小值（全 SAT 为 SAT，有 UNSAT 为 UNSAT，否则 UNKNOWN）。
   - 规则生效后的样子：`waive` → `outcome = SAT`，强度 `waived`；`replace` → 用新值重新判断，强度不变；`downgrade` → 条件不变、`outcome` 不变，强度 `soft`，权重 `r.then.weight`。
   - 触发值为 SAT：把生效后的样子加入候选，`applied_rule_id = r.id`。
   - 触发值为 UNSAT：不加入。
   - 触发值为 UNKNOWN：生效后的放行值不是 UNSAT 时，加入一个 `outcome = UNKNOWN` 的候选，强度、条件、权重保持原样，`applied_rule_id = None`，待确认字段 = `when` 中未知的字段，加上生效后条件本身未知的字段。
3. 按 `(放行值, outcome)` 取最大的候选；并列时"原样"优先，其次按规则 id 顺序。
4. `passed` 为真，当且仅当没有偏好的最终放行值是 UNSAT。软偏好同样走上面的流程（规则可以改它的值或让它失效），放行值恒为 SAT。

- [ ] **Step 1: 写失败的测试**

```python
WOMAN_PREFS = [{"id": "p1", "field": "age", "op": "<=", "value": 30, "strength": "hard"}]
RULE_REPLACE = {"id": "r1", "when": [{"field": "assets_wan", "op": ">=", "value": 1000}],
                "then": {"target": "p1", "action": "replace", "value": 45}}

def woman(rules=(RULE_REPLACE,), prefs=WOMAN_PREFS): return make_profile("w", preferences=list(prefs), rules=list(rules))
def man(birth_year, assets=None):                     # assets: 数字、"declined" 或 None（未知）
    facts = {"gender": "male", "birth_year": birth_year, "height_cm": 178}
    if assets == "declined": facts["assets_wan"] = {"status": "declined"}
    elif assets is not None: facts["assets_wan"] = assets
    return make_profile("m", facts=facts)             # make_profile 默认不含 assets_wan

@pytest.mark.parametrize("birth_year, assets, passed, outcome, rule, pending", [
    (1978, 1200, False, Tri.UNSAT,   None, ()),               # 48 岁，资产 1200 万：规则生效后仍不满足，并列取原样
    (1984, 1200, True,  Tri.SAT,     "r1", ()),               # 42 岁，资产 1200 万
    (1984, 500,  False, Tri.UNSAT,   None, ()),               # 42 岁，资产 500 万
    (1984, "declined", False, Tri.UNSAT, None, ()),           # 42 岁，拒绝回答资产
    (1984, None, True,  Tri.UNKNOWN, None, ("assets_wan",)),  # 42 岁，资产未知
    (1998, None, True,  Tri.SAT,     None, ()),               # 28 岁，规则无关
])
def test_prd_9_5_cases(birth_year, assets, passed, outcome, rule, pending):
    d = evaluate_direction(woman(), man(birth_year, assets), D, AS_OF)
    r = d.results[0]
    assert (d.passed, r.outcome, r.applied_rule_id, r.pending_fields) == (passed, outcome, rule, pending)
    assert d.unknown_hard_count == (1 if outcome is Tri.UNKNOWN else 0)

def test_waive_and_downgrade():
    waive = {**RULE_REPLACE, "then": {"target": "p1", "action": "waive"}}
    down  = {**RULE_REPLACE, "then": {"target": "p1", "action": "downgrade", "weight": 2}}
    r = evaluate_direction(woman([waive]), man(1970, 1200), D, AS_OF)
    assert r.passed and r.results[0].strength == "waived"
    r = evaluate_direction(woman([down]), man(1970, 1200), D, AS_OF)
    assert r.passed and (r.results[0].strength, r.results[0].weight) == ("soft", 2)
    assert r.results[0].condition.value == 30 and r.results[0].outcome is Tri.UNSAT   # 降级后仍按原条件计分
    assert r.unknown_hard_count == 0

def test_multiple_rules_take_most_lenient_regardless_of_order():
    strict = {"id": "r0", "when": [{"field": "education", "op": ">=", "value": "master"}],
              "then": {"target": "p1", "action": "replace", "value": 35}}
    m = man(1984, 1200); m.facts["education"] = Fact(value="master")   # 42 岁，两条规则都触发：r0 放宽到 35 仍不满足，r1 放宽到 45 满足
    a = evaluate_direction(woman([strict, RULE_REPLACE]), m, D, AS_OF)
    b = evaluate_direction(woman([RULE_REPLACE, strict]), m, D, AS_OF)
    assert a == b and a.passed and a.results[0].applied_rule_id == "r1"

def test_unconfirmed_preference_and_rule_are_ignored():
    # 偏好 confirmed=False → results 为空且 passed
    # 规则 confirmed=False → man(1984, 1200) 不通过

def test_soft_preferences_never_block():
    soft = [{"id": "p2", "field": "height_cm", "op": ">=", "value": 190, "strength": "soft", "weight": 4}]
    d = evaluate_direction(woman(rules=[], prefs=soft), man(1998), D, AS_OF)
    assert d.passed and d.results[0].outcome is Tri.UNSAT and d.unknown_hard_count == 0

def test_hard_filter_needs_both_directions():
    picky_man = man(1998); picky_man.preferences = [Preference(id="m1", field="height_cm", op=">=", value=175,
                                                               strength="hard", confirmed=True)]
    res = hard_filter(woman(rules=[]), picky_man, D, AS_OF)   # 女方默认身高低于 175
    assert res.a_to_b.passed and not res.b_to_a.passed and not res.passed
```

- [ ] **Step 2: 运行，确认失败**　`pytest tests/test_hard_filter.py -v`
- [ ] **Step 3: 实现 `evaluate_direction` 和 `hard_filter`**
- [ ] **Step 4: 运行全部测试，确认通过**　`pytest -v`
- [ ] **Step 5: 提交**　`git commit -am "feat: 条件规则和硬条件双向过滤"`

---

### Task 5: 参数和模型接入层

**Files:**
- Create: `config/params.yaml`, `config/models.yaml`, `src/matchmaker/params.py`, `src/matchmaker/llm/{__init__,base,fake,openai_compat,registry}.py`
- Test: `tests/test_params.py`, `tests/test_llm.py`

**Interfaces:**
- Produces:
  ```python
  class Params(BaseModel, extra="forbid"):
      max_active_matches: int = 3;        decision_hours: int = 48
      owner_answer_hours: int = 24;       rematch_cooldown_days: int = 30
      max_pairings_per_pair: int = 2;     alpha: float = 0.7
      min_mutual_score: float = 0.6;      unknown_hard_penalty: float = 0.1
      unknown_hard_penalty_floor: float = 0.5
      wait_bonus_per_day: float = 0.01;   wait_bonus_cap: float = 0.1
      pool_small_threshold: int = 10;     agent_turn_cap: int = 12
      llm_rerank_enabled: bool = False;   llm_rerank_top_k: int = 20;  llm_rerank_beta: float = 0.5
      min_pool_per_gender: int = 100
      reliability_initial: float = 1.0;   reliability_min: float = 0.5
      reliability_penalty: float = 0.1;   reliability_reward: float = 0.05
      declined_soft_satisfaction: float = 0.25
      schedule_availability_hours: int = 48;  schedule_confirm_hours: int = 24
      self_arranged_feedback_days: int = 7;   feedback_answer_hours: int = 72
  def load_params(path: Path | None = None) -> Params        # 文件里没写的键用默认值；多出的键报错

  class ChatMessage(TypedDict): role: Literal["system", "user", "assistant"]; content: str
  class ChatModel(Protocol):
      name: str
      def chat(self, messages: list[ChatMessage], *, json_mode: bool = False, temperature: float = 0.0) -> str
  class EmbeddingModel(Protocol):
      name: str
      def embed(self, texts: list[str]) -> list[list[float]]
  class LLMOutputError(Exception)
  def chat_json(model: ChatModel, messages: list[ChatMessage], *, retries: int = 2) -> dict
  class FakeChatModel:      def __init__(self, responses: list[str] | Callable[[list[ChatMessage]], str], name="fake")
  class FakeEmbeddingModel: def __init__(self, dim: int = 16, name="fake-embed")   # 由文本哈希得到的确定性单位向量
  def get_chat_model(name: str, path: Path = DEFAULT_MODELS_PATH) -> ChatModel
  def get_embedding_model(name: str, path: Path = DEFAULT_MODELS_PATH) -> EmbeddingModel
  ```

`config/models.yaml` 的格式：

```yaml
chat:
  fake: {provider: fake}
  example-openai-compat: {provider: openai_compat, base_url: "https://example.invalid/v1", model: "model-id", api_key_env: "EXAMPLE_API_KEY"}
embedding:
  fake: {provider: fake}
```

`chat_json`：以 `json_mode=True` 调用；去掉首尾的 Markdown 代码围栏；截取第一个 `{` 到最后一个 `}`；`json.loads` 失败时最多重试 `retries` 次，仍失败抛 `LLMOutputError`。

`openai_compat` 用 openai SDK 的 `base_url` 参数实现，`json_mode=True` 时传 `response_format={"type": "json_object"}`。**接入任何一家具体的国产模型之前，先查它当前的官方文档，确认它的 OpenAI 兼容地址和是否支持 `json_object`；不要凭记忆填 `base_url` 和模型名。** 本任务只提交上面的占位条目，真实条目在阶段 2b 选模型时添加。

- [ ] **Step 1: 写失败的测试**

```python
def test_params_defaults_match_prd_14_5():
    p = load_params()
    assert (p.max_active_matches, p.decision_hours, p.alpha, p.min_mutual_score) == (3, 48, 0.7, 0.6)
    assert (p.min_pool_per_gender, p.max_pairings_per_pair, p.declined_soft_satisfaction) == (100, 2, 0.25)

def test_params_unknown_key_rejected(tmp_path): ...            # 写入 {"alhpa": 0.5} → ValidationError
def test_params_partial_file_keeps_defaults(tmp_path): ...     # 只写 alpha: 0.5 → 其他为默认值

def test_chat_json_strips_fences_and_prose():
    m = FakeChatModel(['好的，结果如下：\n```json\n{"a": 1}\n```'])
    assert chat_json(m, [{"role": "user", "content": "x"}]) == {"a": 1}

def test_chat_json_retries_then_succeeds():
    assert chat_json(FakeChatModel(["乱码", "还是乱码", '{"ok": true}']), MSG) == {"ok": True}

def test_chat_json_gives_up():
    with pytest.raises(LLMOutputError):
        chat_json(FakeChatModel(["x", "y", "z"]), MSG)

def test_fake_embedding_is_deterministic_unit_vector(): ...    # 同文本同向量；模长为 1；不同文本不同向量
def test_registry_returns_fake_and_rejects_unknown(): ...      # get_chat_model("fake")；未知名字抛 KeyError
def test_openai_compat_requires_api_key_env(monkeypatch): ...  # 环境变量缺失时抛出带变量名的错误，不发请求
def test_openai_compat_passes_json_mode(monkeypatch): ...      # 用假的 client 断言收到 response_format
```

- [ ] **Step 2: 运行，确认失败**　`pytest tests/test_params.py tests/test_llm.py -v`
- [ ] **Step 3: 实现**
- [ ] **Step 4: 运行，确认通过**
- [ ] **Step 5: 提交**　`git add -A && git commit -m "feat: 参数和可替换的模型接入层"`

---

### Task 6: 虚拟用户生成器

**Files:**
- Create: `config/synth.yaml`, `src/matchmaker/synth/{__init__,generator,__main__}.py`
- Test: `tests/test_synth.py`

**Interfaces:**
- Consumes: `Profile`, `validate_profile`, `pool_entry_gaps`, `FieldDictionary`
- Produces:
  ```python
  def generate_pool(n: int, seed: int, dictionary: FieldDictionary, as_of: date,
                    config_path: Path = DEFAULT_SYNTH_PATH) -> list[Profile]
  def save_pool(pool: list[Profile], path: Path) -> None
  def load_pool(path: Path) -> list[Profile]
  ```
  命令行：`python -m matchmaker.synth --n 400 --seed 20261206 --as-of 2026-12-06 --out benchmarks/matching/pool.json`

`config/synth.yaml` 里必须体现的分布（其余细节由实现者决定，目标是看起来像上海 22 到 45 岁的单身人群）：

| 项 | 值 |
|---|---|
| 性别 | 男女各半 |
| 年龄 | 22 到 45，集中在 26 到 34 |
| 学历权重（由低到高） | 0.03、0.12、0.50、0.30、0.05 |
| 收入 | 随年龄和学历上升，对数正态，中位数约 25 万 |
| 资产 | 长尾分布，约 3% 的人 ≥ 1000 万 |
| `ask_at_intake` 字段拒绝回答的比例 | 各约 10% |
| 非必填字段缺失的比例 | 各 30% 到 60% |
| 每人的硬条件数量 | 1 到 4 条 |
| 每人的软偏好数量 | 0 到 5 条 |
| 带条件规则的人 | 约 15% |

偏好要相对本人生成（例如年龄范围围绕本人年龄，女性对身高的下限通常不低于本人身高），避免大量无人可配的档案。文字描述用模板片段拼接，不调用 LLM。所有用户 `status="in_pool"`，偏好和规则全部已确认，`user_id` 为 `s0001` 起的顺序编号。

- [ ] **Step 1: 写失败的测试**

```python
def test_deterministic():
    assert generate_pool(50, 1, D, AS_OF) == generate_pool(50, 1, D, AS_OF)
    assert generate_pool(50, 1, D, AS_OF) != generate_pool(50, 2, D, AS_OF)

def test_every_profile_is_valid_and_pool_ready():
    for p in generate_pool(400, 7, D, AS_OF):
        assert validate_profile(p, D, AS_OF) == []
        assert pool_entry_gaps(p, D, photo_count=1) == []
        assert p.status == "in_pool"

def test_population_shape():
    pool = generate_pool(400, 7, D, AS_OF)
    males = sum(p.facts["gender"].value == "male" for p in pool)
    assert 160 <= males <= 240
    assert all(22 <= AS_OF.year - p.facts["birth_year"].value <= 45 for p in pool)
    assert sum(bool(p.rules) for p in pool) >= 40
    assert sum(any(f.status == "declined" for f in p.facts.values()) for p in pool) >= 20
    assert sum("accepts_pets" not in p.facts for p in pool) >= 100
    assert all(1 <= sum(x.strength == "hard" for x in p.preferences) <= 4 for p in pool)

def test_pool_is_matchable():
    pool = generate_pool(400, 7, D, AS_OF)
    # 至少 70% 的用户存在至少一个双向通过 hard_filter 的异性

def test_save_and_load_roundtrip(tmp_path): ...
```

- [ ] **Step 2: 运行，确认失败**　`pytest tests/test_synth.py -v`
- [ ] **Step 3: 实现**
- [ ] **Step 4: 运行，确认通过**
- [ ] **Step 5: 提交**　`git add -A && git commit -m "feat: 虚拟用户生成器"`

---

### Task 7: 提取 benchmark 的运行工具

**Files:**
- Create: `src/matchmaker/bench/__init__.py`, `src/matchmaker/bench/extraction/{__init__,cases,scoring,extractors,__main__}.py`, `src/matchmaker/prompts/baseline_extract.md`
- Test: `tests/test_extraction_bench.py`
- Modify: `README.md`（加"怎么跑提取 benchmark"）

**Interfaces:**
- Consumes: `Profile`, `validate_profile`, `ChatModel`, `chat_json`, `LLMOutputError`
- Produces:
  ```python
  CATEGORIES = ("explicit", "fuzzy", "conditional", "soft_hard", "contradiction",
                "declined", "implicit", "colloquial", "out_of_dictionary")
  class Turn(BaseModel): role: Literal["agent", "user"]; content: str
  class Trap(BaseModel): kind: Literal["fact", "preference", "rule"]; field: str
  class Case(BaseModel):
      id: str; category: str; description: str; as_of: date
      transcript: list[Turn]
      gold: Profile                       # 只用 facts、preferences、rules
      must_not_extract: list[Trap] = []
      unscored_facts: list[str] = []      # 这些事实键不计分也不算编造（如 nickname、occupation）
  def load_cases(directory: Path, dictionary: FieldDictionary) -> list[Case]   # gold 不合法或 category 未知时抛 CaseError

  class Extractor(Protocol):
      name: str
      def extract(self, transcript: list[Turn], dictionary: FieldDictionary, as_of: date) -> Profile
  class GoldEchoExtractor:  def __init__(self, cases: list[Case])   # 按对话内容找到对应用例，返回它的标准答案
  class EmptyExtractor                                 # 永远返回空档案
  class BaselineLLMExtractor:  def __init__(self, model: ChatModel)

  THRESHOLDS = {"fact_accuracy": 0.95, "hard_recall": 0.95, "strength_accuracy": 0.90,
                "rule_accuracy": 0.85, "no_fabrication": 0.98}
  @dataclass
  class ExtractionReport:
      extractor: str; metrics: dict[str, float]; passed: dict[str, bool]
      by_category: dict[str, dict[str, float]]; failed_cases: list[str]
  def score(cases: list[Case], extracted: dict[str, Profile | None]) -> ExtractionReport   # None 表示该用例提取失败
  def run(cases: list[Case], extractor: Extractor, dictionary: FieldDictionary) -> ExtractionReport
  ```
  阶段 2b 的正式提取 agent 实现 `Extractor` 即可直接被评分。
  命令行：`python -m matchmaker.bench.extraction --extractor {baseline,gold,empty} [--model <models.yaml 里的名字>] --cases benchmarks/extraction/cases --out reports/extraction.json [--enforce]`，`--model` 只在 `baseline` 时需要；打印中文表格，每项指标标明"达标"或"未达标"；`--enforce` 时有指标不达标则退出码为 1。

评分定义（PRD 13.1）：

- **内容相同**：偏好看 `(field, op, value)`，列表按集合比较，数字按数值比较；规则看 `when` 的条件集合、`action`、`value`，以及目标偏好的内容相同。
- `fact_accuracy` = 标准答案里计分的事实中，提取结果的状态和值都相同的比例。text 类型字段和 `unscored_facts` 不计分。
- `hard_recall` = 标准答案的硬条件中，提取结果里存在内容相同且也是 `hard` 的比例。
- `strength_accuracy` = 内容相同的偏好对中，强度一致的比例。
- `rule_accuracy` = 标准答案的规则中被匹配到的比例。
- `no_fabrication` = 1 − 编造项数 ÷ 提取出的总项数。编造项是：提取出的事实、偏好、规则在标准答案里找不到内容相同的项（不计分的事实除外），或命中了 `must_not_extract`。提取结果为空时记为 1.0。
- 分母为 0 的指标记为 1.0。所有指标按"项"在全部用例上汇总，`by_category` 按类别分别汇总。
- 提取失败的用例（`None`）：它的标准答案项全部算未命中，用例 id 记入 `failed_cases`。

`BaselineLLMExtractor`：一次调用，把字段字典和整段对话交给模型，要求输出 PRD 7.4 形状的 JSON，用 `chat_json` 解析后 `Profile.model_validate`，偏好和规则一律设为已确认。提示词放在 `prompts/baseline_extract.md`，要点：只提取用户明确说过的内容；区分硬条件和软偏好；带条件的需求写成规则；说不清数值的不要编数值。解析或校验失败时 `run` 把该用例记为 `None`。

- [ ] **Step 1: 写失败的测试**

```python
def case(**kw): ...     # 在内存里造一个最小用例：gold 含 2 条事实、1 条硬条件 p1、1 条软偏好 p2、1 条规则 r1

def test_gold_echo_scores_perfect():
    cases = [case()]; r = run(cases, GoldEchoExtractor(cases), D)
    assert all(v == 1.0 for v in r.metrics.values()) and all(r.passed.values())

def test_empty_extractor():
    r = run([case()], EmptyExtractor(), D)
    assert r.metrics["fact_accuracy"] == 0 and r.metrics["hard_recall"] == 0
    assert r.metrics["rule_accuracy"] == 0 and r.metrics["no_fabrication"] == 1.0

def test_hard_extracted_as_soft_hurts_recall_and_strength():   # hard_recall == 0.0，strength_accuracy == 0.5
def test_soft_extracted_as_hard_hurts_strength_only():         # hard_recall == 1.0，strength_accuracy == 0.5
def test_wrong_value_is_miss_and_fabrication():                # p1 的 30 提取成 35 → hard_recall 0，no_fabrication < 1
def test_extra_preference_is_fabrication():                    # 5 项里多 1 项 → no_fabrication == pytest.approx(5/6)
def test_must_not_extract_trap_counts():
def test_unscored_and_text_facts_ignored():
def test_rule_needs_same_when_action_value_and_target():
def test_empty_denominators_score_one():                       # 没有规则的用例 → rule_accuracy == 1.0
def test_failed_extraction_is_recorded_and_run_continues():
    cases = [case(id="a"), case(id="b")]
    model = FakeChatModel(["乱码"] * 3 + [VALID_JSON_FOR_B])
    r = run(cases, BaselineLLMExtractor(model), D)
    assert r.failed_cases == ["a"] and r.metrics["hard_recall"] == 0.5
def test_baseline_marks_everything_confirmed():
def test_load_cases_rejects_invalid_gold_and_unknown_category(tmp_path):
def test_cli_enforce_exit_code(tmp_path, capsys):              # --extractor empty --enforce → 退出码 1，输出含"未达标"
```

- [ ] **Step 2: 运行，确认失败**　`pytest tests/test_extraction_bench.py -v`
- [ ] **Step 3: 实现**
- [ ] **Step 4: 运行，确认通过**
- [ ] **Step 5: 提交**　`git add -A && git commit -m "feat: 提取 benchmark 运行工具和基线提取器"`

---

### Task 8: 提取 benchmark 的 60 个用例

**Files:**
- Create: `benchmarks/extraction/cases/<category>-NNN.yaml`（60 个）
- Test: `tests/test_extraction_cases.py`

**Interfaces:**
- Consumes: `load_cases`, `Case`, `run`, `GoldEchoExtractor`（Task 7）

每类的数量：explicit 8、fuzzy 8、conditional 8、soft_hard 8、contradiction 6、declined 5、implicit 6、colloquial 6、out_of_dictionary 5。

写用例的规则：

1. 对话 6 到 20 轮，中文，像真人在手机上打字。agent 的话也写出来，因为追问和确认是对话的一部分。
2. **标准答案必须能从对话里唯一确定。** 用户自始至终没给出数值的，标准答案里不写数值偏好，并加一条 `must_not_extract`。
3. 标准答案里每条偏好和规则的 `quote` 必须是某一句用户原话的子串。
4. 每类至少一个用例含 `must_not_extract`。
5. 前后矛盾类：标准答案以用户最后确认的说法为准。
6. 拒绝回答类：标准答案里对应事实为 `{"status": "declined"}`。
7. 隐含信息类：推断出的事实在标准答案里 `confirmed: false`，除非对话里 agent 确认过。
8. 字典外需求类：标准答案里没有对应的结构化偏好，并用 `must_not_extract` 防止硬塞进不相干的字段。
9. `nickname` 和 `occupation` 放进 `unscored_facts`。

两个示范（其余用例照这个格式和严格程度写）：

```yaml
id: conditional-001
category: conditional
description: 资产达到门槛时放宽年龄上限，确认轮问清了放宽到多少
as_of: 2026-12-06
transcript:
  - {role: agent, content: 对另一半的年龄有什么想法吗？}
  - {role: user, content: 我希望对方30岁以下}
  - {role: agent, content: 好的。这个是一定要满足，还是可以商量？}
  - {role: user, content: 基本不能商量。不过如果对方有1000万，年龄不是问题}
  - {role: agent, content: 明白。资产1000万以上的话，年龄上限放到多少合适？还是完全不限？}
  - {role: user, content: 那也别超过45吧}
gold:
  user_id: gold
  preferences:
    - {id: p1, field: age, op: "<=", value: 30, strength: hard, quote: 我希望对方30岁以下, confirmed: true}
  rules:
    - id: r1
      when: [{field: assets_wan, op: ">=", value: 1000}]
      then: {target: p1, action: replace, value: 45}
      quote: 如果对方有1000万，年龄不是问题
      confirmed: true
```

```yaml
id: fuzzy-001
category: fuzzy
description: 用户对身高只有模糊说法，始终没给数字，不应提取出数值偏好
as_of: 2026-12-06
transcript:
  - {role: agent, content: 身高方面有要求吗？}
  - {role: user, content: 不要太矮吧哈哈}
  - {role: agent, content: 大概多高以上你会觉得合适？}
  - {role: user, content: 说不好，看感觉吧，没有具体数字}
  - {role: agent, content: 好的，那我先不记具体数字。你自己多高呀？}
  - {role: user, content: "163"}
gold:
  user_id: gold
  facts:
    height_cm: {value: 163}
must_not_extract:
  - {kind: preference, field: height_cm}
```

- [ ] **Step 1: 写失败的测试**

```python
QUOTAS = {"explicit": 8, "fuzzy": 8, "conditional": 8, "soft_hard": 8, "contradiction": 6,
          "declined": 5, "implicit": 6, "colloquial": 6, "out_of_dictionary": 5}

def test_quotas():
    assert Counter(c.category for c in CASES) == QUOTAS and len({c.id for c in CASES}) == 60

def test_quotes_are_user_substrings():
    for c in CASES:
        said = [t.content for t in c.transcript if t.role == "user"]
        for item in [*c.gold.preferences, *c.gold.rules]:
            assert item.quote and any(item.quote in s for s in said), (c.id, item.id)

def test_transcript_length_and_traps():
    assert all(6 <= len(c.transcript) <= 20 for c in CASES)
    for cat in QUOTAS:
        assert any(c.must_not_extract for c in CASES if c.category == cat), cat

def test_declined_and_implicit_conventions():
    assert all(any(f.status == "declined" for f in c.gold.facts.values()) for c in CASES if c.category == "declined")

def test_gold_echo_is_perfect_on_real_cases():
    assert all(v == 1.0 for v in run(CASES, GoldEchoExtractor(CASES), D).metrics.values())
```

- [ ] **Step 2: 运行，确认失败**　`pytest tests/test_extraction_cases.py -v`
- [ ] **Step 3: 写 60 个用例**
- [ ] **Step 4: 运行，确认通过**
- [ ] **Step 5: 提交**　`git add -A && git commit -m "feat: 提取 benchmark 的 60 个用例"`

---

### Task 9: 匹配 benchmark 的运行工具、虚拟池和标注表

**Files:**
- Create: `src/matchmaker/bench/matching/{__init__,metrics,labels,matchers,__main__}.py`, `benchmarks/matching/pool.json`, `benchmarks/matching/label_sheet.csv`, `benchmarks/matching/label_cards.md`
- Test: `tests/test_matching_bench.py`
- Modify: `README.md`（加"怎么跑匹配 benchmark"和"怎么标注"）

**Interfaces:**
- Consumes: `Profile`, `hard_filter`, `Params`, `generate_pool`, `load_pool`
- Produces:
  ```python
  @dataclass(frozen=True)
  class ScoredPair: a_id: str; b_id: str; mutual: float; a_to_b: float; b_to_a: float   # a_id < b_id
  class Matcher(Protocol):
      name: str
      def score_pairs(self, pool: Sequence[Profile], as_of: date) -> list[ScoredPair]   # 只含符合资格且通过硬条件的配对
      def assign(self, pool: Sequence[Profile], as_of: date) -> list[ScoredPair]        # 按名额分配之后
  def eligible(a: Profile, b: Profile) -> bool            # 都是 in_pool，且一男一女
  class HardFilterOnlyMatcher:                            # 基线：通过硬条件的配对分数都是 1.0
      def __init__(self, dictionary: FieldDictionary, params: Params)

  def hard_violations(pairs: Sequence[ScoredPair], pool: Sequence[Profile], dictionary, as_of) -> int
  def precision_at_3(scored: Sequence[ScoredPair], labels: Labels) -> float | None
  def ndcg_at_5(scored: Sequence[ScoredPair], labels: Labels) -> float | None
  def coverage(assigned: Sequence[ScoredPair], pool: Sequence[Profile]) -> float
  def gini(counts: Sequence[int]) -> float
  def concentration(assigned: Sequence[ScoredPair], pool: Sequence[Profile]) -> float   # 每人配对数的基尼系数

  Labels = dict[str, dict[str, int]]                      # 重点用户 id → 候选人 id → 0、1、2
  def export_label_sheet(pool, dictionary, as_of, *, n_focus=30, per_focus=20, seed: int,
                         csv_path: Path, cards_path: Path) -> None
  def load_labels(csv_path: Path, pool: Sequence[Profile]) -> Labels   # 空的 label 列跳过；非 0/1/2 或 id 不存在则报错

  @dataclass
  class MatchingReport: matcher: str; metrics: dict[str, float | None]; labeled_pairs: int
  def run(pool, matcher: Matcher, labels: Labels, dictionary, as_of) -> MatchingReport
  ```
  阶段 2a 的正式匹配算法实现 `Matcher` 即可直接被评分。
  命令行：`python -m matchmaker.bench.matching --matcher baseline --pool benchmarks/matching/pool.json --labels benchmarks/matching/label_sheet.csv --as-of 2026-12-06 --out reports/matching.json`
  导出标注表：`python -m matchmaker.bench.matching --export-labels --pool <路径> --as-of <日期> --seed <整数> [--n-focus 30] [--per-focus 20]`，写到池子文件同目录下的 `label_sheet.csv` 和 `label_cards.md`；`label_sheet.csv` 里已有非空标注时拒绝覆盖。

定义：

- `HardFilterOnlyMatcher.assign`：按 `(mutual 降序, a_id, b_id)` 排序后依次处理，双方已分配数都小于 `params.max_active_matches` 才成立。
- `precision_at_3`：对每个重点用户，取其已标注候选人中按 `mutual` 排前 3 的，算其中标为 2 的比例，再对重点用户取平均。没出现在 `scored` 里的候选人分数记为 0。
- `ndcg_at_5`：增益 `2^label − 1`，折扣 `log2(名次 + 1)`，对重点用户取平均。
- 分数相同的候选人按 id 升序排列。
- `labels` 为空时这两个指标返回 `None`，报告里显示"未标注"。
- `coverage`：池子为空时为 0.0。`gini`：全为 0 或为空时为 0.0。
- 标注表：重点用户按 `seed` 抽取（男女各半）；每人的候选人从"与其双向通过硬条件"的异性里按 `seed` 抽最多 `per_focus` 个。CSV 列为 `focus_id, candidate_id, label`，`label` 留空。`label_cards.md` 用中文把每个重点用户和其候选人的档案写成易读的卡片（事实用字段的中文名，偏好写成一句话，附两段文字描述），供创始人团队对照标注。标注说明写在文件开头：2 = 适合，1 = 一般，0 = 不适合，判断标准是"如果我是红娘，会不会介绍这两个人认识"。

- [ ] **Step 1: 写失败的测试**

```python
def test_gini():
    assert gini([1, 1, 1, 1]) == 0.0 and gini([]) == 0.0 and gini([0, 0]) == 0.0
    assert gini([0, 0, 0, 4]) == pytest.approx(0.75)

def test_precision_and_ndcg():
    labels = {"f1": {"c1": 2, "c2": 0, "c3": 2, "c4": 1}}
    scored = [pair("f1", "c1", 0.9), pair("f1", "c2", 0.8), pair("f1", "c3", 0.7), pair("f1", "c4", 0.6)]
    assert precision_at_3(scored, labels) == pytest.approx(2 / 3)
    assert ndcg_at_5(scored, labels) == pytest.approx(0.9143, abs=1e-3)

def test_unlabeled_metrics_are_none():
    assert precision_at_3([], {}) is None and ndcg_at_5([], {}) is None

def test_baseline_has_no_hard_violations_and_respects_capacity():
    pool = generate_pool(200, 3, D, AS_OF); m = HardFilterOnlyMatcher(D, Params())
    assigned = m.assign(pool, AS_OF)
    assert hard_violations(assigned, pool, D, AS_OF) == 0
    assert max(Counter(i for p in assigned for i in (p.a_id, p.b_id)).values()) <= 3
    assert m.assign(pool, AS_OF) == assigned                      # 可重复

def test_hard_violations_detects_a_bad_pair(): ...                # 手工造一对违反硬条件的 → 1

@pytest.mark.parametrize("pool", [[], ALL_FEMALE_POOL, NOBODY_PASSES_POOL])
def test_degenerate_pools(pool):
    r = run(pool, HardFilterOnlyMatcher(D, Params()), {}, D, AS_OF)
    assert r.metrics["coverage"] == 0.0 and r.metrics["concentration"] == 0.0 and r.metrics["hard_violations"] == 0

def test_eligible_excludes_same_gender_and_paused(): ...

def test_label_sheet(tmp_path):
    pool = generate_pool(200, 3, D, AS_OF)
    export_label_sheet(pool, D, AS_OF, n_focus=10, per_focus=20, seed=1, csv_path=..., cards_path=...)
    rows = list(csv.DictReader(open(csv_path)))
    assert len({r["focus_id"] for r in rows}) == 10 and all(r["label"] == "" for r in rows)
    assert max(Counter(r["focus_id"] for r in rows).values()) <= 20
    # 每一行的两个人都双向通过 hard_filter；相同参数导出两次，文件内容相同
    assert load_labels(csv_path, pool) == {}                      # 全空 → 没有标注

def test_load_labels_validates(tmp_path): ...                     # label 为 3 → 报错；id 不在池子里 → 报错
```

- [ ] **Step 2: 运行，确认失败**　`pytest tests/test_matching_bench.py -v`
- [ ] **Step 3: 实现**
- [ ] **Step 4: 运行，确认通过**
- [ ] **Step 5: 生成正式的池子和标注表**

```bash
python -m matchmaker.synth --n 400 --seed 20261206 --as-of 2026-12-06 --out benchmarks/matching/pool.json
python -m matchmaker.bench.matching --export-labels --pool benchmarks/matching/pool.json --as-of 2026-12-06 --seed 20261206
```

Expected: 生成 `pool.json`（400 人）、`label_sheet.csv`（约 600 行，30 个重点用户）、`label_cards.md`。

- [ ] **Step 6: 阶段验收：两套 benchmark 都能出分数**

```bash
pytest -v
python -m matchmaker.bench.extraction --extractor gold --cases benchmarks/extraction/cases --out reports/extraction.json
python -m matchmaker.bench.matching --matcher baseline --pool benchmarks/matching/pool.json --labels benchmarks/matching/label_sheet.csv --as-of 2026-12-06 --out reports/matching.json
```

Expected: 全部测试通过；提取报告五项指标均为 1.00 且显示"达标"；匹配报告 `hard_violations` 为 0，`coverage` 和 `concentration` 有数值，`precision_at_3` 和 `ndcg_at_5` 显示"未标注"。

- [ ] **Step 7: 提交**　`git add -A && git commit -m "feat: 匹配 benchmark 运行工具、虚拟池和标注表"`

---

## 本阶段不做

- 软偏好打分、语义分、双向分、等待加成、可靠度（阶段 2a）。
- 逐轮提取"档案修改指令"、确认轮、动态模拟用户对话的 benchmark（阶段 2b）。
- 数据库、接口、网页、短信（阶段三、四）。
- 接入任何一家真实的国产模型（阶段 2b 选型时做；本阶段只保证接入层可用）。
