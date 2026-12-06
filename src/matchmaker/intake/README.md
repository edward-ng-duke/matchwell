# 个人 agent：对话与提取（阶段 2b）

这个包实现个人 agent 的第一段工作：和用户聊天，把用户说的话变成结构化档案（事实、偏好、规则、文字描述），
确认无误后标记为可以入池（PRD 第 7、8 章）。这里只有"引擎"，没有网络接口和数据库，阶段三把它接上。

## 一、每一轮怎么走：三步

```
用户的一条消息
   │
   ▼
① 提取模型（TurnExtractor，提示词 prompts/intake_extract.md）
   读：字段字典、当前档案、最近 12 条对话、上一轮 agent 在问什么（awaiting）
   出：一串修改操作（JSON 的 ops），只针对用户最后一条消息
   │      模型调用失败、输出不合格 → 当作"什么也没提取到"，对话照常继续
   ▼
② 确定性代码（不调用模型）
   apply_patch   逐条检查并应用修改操作：引用必须是用户原话、值必须合法、不能改 verified/status……
                 不合格的操作被拒绝（Rejected，附原因），其余照常生效
   absorb        根据上一轮在问什么，理解用户的"对""不是""可以商量""选 A"等信号：确认、降级、改权重……
   next_goal     按固定的规则表决定下一步做什么，产出一个 Goal（种类 + 字段/编号 + 必须原样说的文字 content）
   │
   ▼
③ 回复模型（Responder，提示词 prompts/intake_respond.md）
   把 Goal 说成一两句自然的话；Goal 带 content 时，content 原样接在后面（模型不能改写）
          模型调用失败或回复过长 → 用 texts.py 里的固定文字（fallback_text）
```

要点：**模型不能直接改档案**，所有改动都经过 `apply_patch`；偏好、规则、自定义问题的 `quote` 必须是用户某条消息的原文片段；
下一步问什么由规则表决定，不由模型决定；任何一次模型调用失败都不会让对话中断。

文字描述（"我是什么样的人""我想找什么样的人"）由 `prompts/intake_texts.md` 起草，用户确认后才生效；
起草失败时改为请用户自己写（Goal `draft_texts`，`field` 指明正在写哪一段）。

## 二、阶段和 Goal

```
basics ──► needs ──► confirm ──► texts ──► notice ──► done（ready_for_pool = 真）
  │          ▲          │          ▲          │
  │          └──────────┘          └──────────┘
  │   （需求轮数到上限或用户说"没别的了"进入 confirm；之后改了偏好/规则会回到 confirm 重新念总结；
  │     入池前发现文字描述还缺会回到 texts）
  └──► blocked（出生年份显示未满 18 岁，之后只回固定文字，不再调用任何模型）
```

| Goal | 什么时候出现 | 说什么 |
|---|---|---|
| `greet` | 对话刚开始 | 打招呼，问怎么称呼 |
| `ask_fact` | basics 阶段：入池必填的事实还不知道，或"会问、可不答"的字段还没问过；notice 阶段发现必填项缺失；入池后某个必填项变成未知（用户收回了说过的值） | 问一项事实 |
| `explain_decline` | 用户刚拒绝回答某一项 | 说明不填的后果（content 固定） |
| `ask_needs` | needs 阶段 | 问对另一半的要求 |
| `confirm_items` | 有未确认的偏好、规则、推断出的事实、自定义确认项、补充事实（每次最多 3 条；补充事实确认前只用于匹配） | 复述，请用户确认（content 固定） |
| `ask_change` | 用户刚否认了对已确认条目的修改：已恢复原来的版本（偏好连同当时指向它的规则） | 说明先按原来的记着，问想怎么改（content 固定） |
| `probe_hard` | confirm 阶段：已确认、还没追问过的硬条件 | 用一个刚好不满足的例子问"愿意认识吗"（content 固定） |
| `clarify_rule` | confirm 阶段：有"满足某条件就不看某要求"的规则还没澄清 | 问那条要求是放宽到某个范围，还是完全不限（content 固定） |
| `clarify_vague` | 用户说过说不清具体范围的需求（提取模型输出 `note_vague`，记在状态的 `vague_notes` 里）：confirm 阶段排在 `clarify_rule` 之后、`tradeoff` 之前；念完总结后才说的，在起草文字、入池之前问；入池后说的，在 `ongoing_ack` 之前问 | 引用原话问一次具体指什么（content 固定）。对应字段有了偏好、或用户说没要求时清掉；问过仍没结果的写进起草「我想找什么样的人」的素材（`ideal_partner_material`） |
| `tradeoff` | confirm 阶段：加分项之间的权重还没比较过（最多 4 题） | 二选一（content 固定） |
| `pool_small` | 硬条件下符合的人太少（需要接入池子计数，阶段三才接） | 告诉用户人数，问有没有哪条可以放宽（content 固定） |
| `readback` | confirm 阶段最后 | 念全部要求的总结（含自定义确认项、补充事实），请用户确认（content 固定） |
| `readback_which` | 用户对这一份总结只说了"不对"、没说哪一条 | 问哪一条不对（content 固定）；还是没说的话同一份总结最多重念一次 |
| `draft_texts` | 进入 texts 阶段 | 起草两段文字；起草失败时请用户自己写 |
| `confirm_texts` | 两段文字都有了 | 给用户看，请确认或修改（content 固定） |
| `visibility_notice` | notice 阶段第一步 | 说明哪些信息对方能看到、哪些只用来匹配（content 固定） |
| `upload_photo` | 照片还没传；或入池后照片数变成 0 | 请用户上传照片 |
| `done` | 一切齐全 | 告诉用户已开始匹配 |
| `ongoing_ack` | 入池之后用户又说话 | 简短回应；改了要求会照常提取 |
| `underage` | 未满 18 岁 | 固定文字，拒绝服务 |

规则表的完整内容见 `docs/superpowers/plans/2026-12-06-phase2b-intake-agent.md` 的 Task 3，代码在 `controller.py`
（`absorb` 和 `_decide`，注释里标了对应的行号）。可调参数在 `config/intake.yaml`。

### 留给阶段三的事项

阶段 2b 审查时发现、负责人决定放到阶段三处理的：

- **入池后的修改**（审查报告 J）：入池后两段文字改不了；新加的硬条件不举例追问；没有池子人数反馈（PRD 8.5，第 12 行的 `pool_counter` 要接上 2a 的实现）。
- **手写文字模式**（审查报告 K）：起草失败、请用户自己写文字时，用户那条消息整条当作文字、不经过提取，这时说的要求不会进结构化偏好。
- **`ready_for_pool` 变化的通知**：入池后用户拒绝回答必填项、收回必填项的值、照片数变成 0 时，`ready_for_pool` 会静默变假（变回真也一样）。阶段三要把它的变化当成事件处理：提醒用户、通知匹配侧把人移出或放回池子。

## 三、怎么在 `config/models.yaml` 里加一家模型

1. **先查这家模型当前的官方文档**，确认三件事：OpenAI 兼容接口的地址（`base_url`，一般以 `/v1` 结尾）、模型名、
   是否支持 `response_format: {"type": "json_object"}`。不要凭记忆填写。
2. 在 `chat:` 下面加一行，名字自己起：

   ```yaml
   chat:
     some-model: {provider: openai_compat, base_url: "https://<官方文档给的地址>/v1", model: "<官方模型名>", api_key_env: "SOME_MODEL_API_KEY"}
   ```

3. 密钥只放在环境变量里（名字就是 `api_key_env` 的值），**不要写进这个文件或仓库里任何文件**：

   ```bash
   export SOME_MODEL_API_KEY=...
   ```

4. 先用静态 benchmark 跑几个用例试通（见下一节），确认能返回合法 JSON，再跑完整对比。

提取模型、回复模型和模拟用户模型都从这里按名字取。`fake` 是不联网的假模型，每次调用都失败，
用来检查流程能不能跑通（分数接近 0 是预期的）。

## 四、怎么跑

所有命令在仓库根目录执行。报告写在 `reports/`（不进 git）。

**静态**：把 `benchmarks/extraction/cases` 里 60 个写好的对话逐轮重放给提取模型（每条用户消息调用一次），
最后和标准答案比对。

```bash
.venv/bin/python -m matchmaker.bench.extraction --extractor intake --model some-model --cases benchmarks/extraction/cases --out reports/extraction-some-model.json --enforce
```

`--enforce`：任何一项没达标时以非 0 退出。`--extractor gold` 直接用标准答案当提取结果，用来检查评分程序本身（必须全部 1.00）。

**动态**：用一个模型扮演虚拟用户（`prompts/sim_user.md`，人物从虚拟用户池里抽，每人一种说话风格），
和完整的个人 agent 从打招呼一直聊到入池，结束后把最终档案和这个人的真实档案比对。动态只通过对比命令运行（不加 `--static-only`）。

**对比**：同一批用例、同一批人物、同一个模拟用户模型，每个被比较的模型一行：

```bash
.venv/bin/python -m matchmaker.bench.extraction.compare --models model-a,model-b --sim-model model-c --cases benchmarks/extraction/cases --pool benchmarks/matching/pools/tight.json --personas 20 --seed 20261206 --as-of 2026-12-06 --out reports/model-comparison.json
```

- `--static-only`：只跑静态（快、便宜，先用它筛一轮）。
- `--max-user-turns`：每段动态对话最多几条用户消息（默认 60），到了还没入池算未完成。
- 模拟用户模型最好不要和被比较的模型是同一个，以免"自己和自己聊"。
- 每段动态对话要调用几十次模型（每轮：提取一次、回复一次、模拟用户一次），20 个人物 × N 个模型，注意费用。

不联网的冒烟测试（检查命令能跑通、能打印表格）：

```bash
.venv/bin/python -m matchmaker.bench.extraction.compare --models fake --sim-model fake --cases benchmarks/extraction/cases --pool benchmarks/matching/pools/tight.json --personas 4 --seed 20261206 --as-of 2026-12-06 --out reports/model-comparison-fake.json
```

## 五、每个指标怎么读

**提取五项**（静态和动态都有，达标线在 `bench/extraction/scoring.py` 的 `THRESHOLDS`）：

| 列名 | 指标 | 含义 | 达标线 |
|---|---|---|---|
| 事实 | `fact_accuracy` | 标准答案里计分的事实，提取结果的状态（已知/拒绝回答）、值、是否已确认都对的比例 | ≥ 0.95 |
| 硬召回 | `hard_recall` | 标准答案的硬条件里，被提取出来且也是硬条件的比例。**最重要**：漏掉硬条件会推荐对方绝对不接受的人 | ≥ 0.95 |
| 硬软 | `strength_accuracy` | 内容对上的偏好里，硬/软判断一致的比例 | ≥ 0.90 |
| 规则 | `rule_accuracy` | 标准答案的条件规则里被正确提取的比例 | ≥ 0.85 |
| 无编造 | `no_fabrication` | 1 − 编造的项 ÷ 提取出的全部项。编造 = 标准答案里没有、用户也没说过的内容 | ≥ 0.98 |
| 陷阱 | `trap_hits` | 命中"不该提取"陷阱的次数（如把"我前任 180"当成要求） | = 0 |

**动态另外三项**：

| 列名 | 指标 | 含义 |
|---|---|---|
| 完成率 | `completion_rate` | 走到入池（done 且 ready_for_pool）的人物比例。低说明 agent 会卡住、绕圈或问不出必填项 |
| 轮数 | `median_user_turns` | 走完的人物用了几条用户消息（中位数）。越少越省用户的时间；没人走完时显示"—" |
| 未确认 | `unconfirmed_rate` | 结束时还没被用户确认的偏好和规则的比例。走完的对话应接近 0 |

动态评分的口径：事实只对"入池必填"和"会问、可不答"的字段计分（agent 只主动问这些），文字类字段和昵称不计分；
偏好和规则全部计分。模拟用户本身也会出错（说了卡片上没有的话、忘了提某条要求），所以动态分数天然比静态低，
主要用来**横向比较**模型，而不是看绝对值。

**成本三项**（静态阶段）：`调用/例` 平均每个用例调用几次模型；`总字数` 输入加输出的字符数（粗略代表 token 用量）；
`秒/次` 平均每次调用耗时。

**怎么选模型**：静态六项全部达标是前提；达标的模型里先比动态的硬召回和无编造，再比完成率，最后比耗时和成本。
JSON 报告里有每个用例、每个人物的明细（包括动态对话结束时的完整档案），可以逐个看错在哪里。
