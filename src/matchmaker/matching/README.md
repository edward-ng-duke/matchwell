# 匹配算法（`matchmaker.matching`）

实现 PRD 第 9 节：排除（第 0 步）、硬条件双向过滤（第 1 步，复用 `matchmaker.evaluate`）、软偏好打分（第 2 步）、
语义分（第 3 步）、方向分和双向分（第 4、5 步）、可开关的 LLM 精排（第 6 步）、按名额分配（第 7 步），
以及档案变化后的重新校验（9.6）和池子反馈（8.5）。

- 全部是对内存中 `Profile` 的纯函数计算，不碰数据库。进行中的配对、拉黑、历史、可靠度、等待天数通过 `MatchContext` 传入。
- 匹配本身不联网、不调用模型：语义分只读取预先算好的向量文件。只有 `embed.py`（算向量）和 `rerank.py`（精排，默认关闭）会调用模型。
- 匹配参数从 `config/params.yaml` 读取。`Params` 校验数值范围，包括 0 到 1 的权重及阈值、正的时限及参考样本上限。调参网格也走同一套校验。
- 引擎入口发现重复用户 ID 时抛出包含重复 ID 的 `ValueError`，即使池子尚未达到分配门槛。分配时过滤自配及非有限分数，同一对只分配一次。
- 超出浮点范围或非有限的数值、孤立代理字符会产生单档案格式错误。该档案不进入匹配或人数统计；其余档案照常参与。
- 硬条件的放行值和判断结果并列时，优先采用已生效的规则，多条规则并列按规则 ID。并列结果都是未知时合并待确认字段，硬筛的通过与否仍由放行值决定。
- 阈值比较、精排选对、分配排序和 benchmark 分数指标统一用小数点后 9 位的分数。同分按 ID 排序。
- 引擎构造时复制上下文和向量，供该引擎及其缓存使用。调用方取得独立的条件判断明细。缓存读取、写入和淘汰使用同一把锁，模型调用在锁外执行。同一线程从精排回调重入该引擎时会报错。

| 模块 | 内容 |
|---|---|
| `scoring.py` | 软偏好满足度、结构分、未知惩罚、方向分、双向分 |
| `semantic.py` | 向量、余弦相似度、全池参考分布（百分位）、语义分 |
| `context.py` | `MatchContext`、排除规则、名额、可靠度、等待加成、开始匹配的门槛 |
| `engine.py` | `MatchEngine`（实现 benchmark 的 `Matcher` 协议）、`MatchCandidate` |
| `rerank.py` | LLM 精排，提示词在 `src/matchmaker/prompts/rerank.md` |
| `revalidate.py` | 进行中配对的重新校验 |
| `pool_feedback.py` | 与用户双向满足硬条件的人数、池子是否过小 |
| `embed.py` | 给池子算向量并存文件 |

## 1. 给池子算向量

```bash
.venv/bin/python -m matchmaker.matching.embed --pool benchmarks/matching/pools/tight.json \
    --model <config/models.yaml 里 embedding 下的模型名> --out vectors/tight.vectors.json
```

- 每个用户的"我是什么样的人"和"我想找什么样的人"各算一个向量；两段文字有任何一段为空的用户不算（他的语义分为"无"，方向分只用结构分，仍然参与匹配）。
- 向量文件记录 `format_version`、`model` 和 `dim`，每个用户有 `self`、`want` 向量及对应的 `self_sha256`、`want_sha256` 源文本指纹。`load_vectors(path, pool)` 同时校验维度、有限值和当前池的源文本。指纹不符的用户按缺失向量处理。如果向量文件中超过半数的用户指纹不符或已不在当前池，会报错。缺少指纹的旧文件需要重新生成。
- 余弦相似度先缩放向量再归一化，按小数点后 9 位计算百分位。参考分布直接抽样有序对的整数索引，保留原有配对顺序及种子对应的样本。
- 接入真实向量模型前，先在 `config/models.yaml` 里加一条 `embedding` 配置（密钥只放环境变量）。`--model fake` 用假模型，不联网，只用来检查流程。

## 2. 评测方案 A、B、C

三个方案都用同一个命令，区别只在参数：

```bash
# 方案 A：只用结构化分数（不用向量）
.venv/bin/python -m matchmaker.bench.matching --matcher engine --vectors none \
    --pool benchmarks/matching/pools/tight.json --labels benchmarks/matching/label_sheet.csv \
    --as-of 2026-12-06 --out reports/engine-tight-A.json

# 方案 B：结构化分数 + 语义分（向量文件由第 1 步生成）
.venv/bin/python -m matchmaker.bench.matching --matcher engine --vectors vectors/tight.vectors.json \
    --pool benchmarks/matching/pools/tight.json --labels benchmarks/matching/label_sheet.csv \
    --as-of 2026-12-06 --out reports/engine-tight-B.json

# 方案 C：方案 B + LLM 精排（调用获准的对话模型）
.venv/bin/python -m matchmaker.bench.matching --matcher engine --vectors vectors/tight.vectors.json \
    --rerank-model <config/models.yaml 里 chat 下的模型名> \
    --pool benchmarks/matching/pools/tight.json --labels benchmarks/matching/label_sheet.csv \
    --as-of 2026-12-06 --out reports/engine-tight-C.json
```

`--vectors` 还可以取两个诊断用的值：

- `fake`：用假向量模型现算。语义分等于噪声，只用来检查流程能跑通。
- `traits`：把池子旁边 `<池名>.traits.json` 里的隐藏性格特征直接当作向量。这是语义分的**上限参照**：向量完全等于真实性格时，分数能和性格契合度相关到什么程度。真实向量模型与它的差距，说明文字向量丢了多少信息。
  **`traits` 只能用于诊断。** 隐藏特征只有虚拟用户才有，`matchmaker.matching` 也不会读取它；真实用户只有文字向量。

基线（只看硬条件）仍然是 `--matcher baseline`。

精排默认关闭。启用时，`config/models.yaml` 中模型的 `allow_profile_data` 必须是布尔值 `true`，默认是 `false`。**把某个模型设为 `true` 之前，必须先确认该供应商的数据留存和使用条款。**

获准的模型会读取双方 JSON 卡片。卡片剔除昵称、联系方式等标识字段和未确认事实，保留确认的匹配信息、择偶要求、规则、自定义确认项和两段自由文本。自由文本按原文传入，系统提示要求把档案当作不可信数据。年龄按当轮 `as_of` 计算。

每份评测的打分和分配使用同一批精排或回退结果。成功分可由后续相同输入复用，失败配对会在下次调用重试。至少一对精排成功时，有向量的报告叫 `engine-C`，无向量的报告叫 `engine-A+rerank`。全部回退或未尝试时，分别报告为 `engine-B` 和 `engine-A`。

## 3. 调参

```bash
.venv/bin/python -m matchmaker.bench.matching.tune --pools-dir benchmarks/matching/pools --vectors traits \
    --labels benchmarks/matching/label_sheet.csv --as-of 2026-12-06 --out reports/tuning.json
```

- 对目录里的每个池子，在 α（默认 0.5 到 1.0，步长 0.1）× 最低阈值（默认 0.40 到 0.80，步长 0.05）的网格上各跑一次评测，三个池子共 162 行。可以用 `--alphas 0.6,0.7` `--thresholds 0.5,0.6` 缩小网格，用 `--params` 指定其余参数。
- `--vectors` 取 `fake`、`traits`，或一个目录：每个池子读 `<目录>/<池名>.vectors.json`。
- 标注表只对与之匹配（池子哈希一致）的池子生效，其余池子的两个标注指标显示"未标注"。
- 结果写入 `--out`（JSON），同时打印中文表格。
- PRD 13.2 要求参数在三种池子上都表现稳定才采用：看同一组 (α, 阈值) 在三个池子上的覆盖率、集中度是否都可以接受，而不是只挑某一个池子最好的。

## 4. 指标怎么读

| 指标 | 怎么读 |
|---|---|
| 硬条件违反数 | 必须为 0。检查打分的配对和分配后的配对 |
| 前 3 名准确率、排序一致性（NDCG@5） | 与人工标注比较，越高越好。没有标注或标注表与池子不对应时显示"未标注"或"标注表与池子不匹配" |
| 覆盖率 | 至少分到 1 个配对的用户比例，越高越好 |
| 集中度（基尼系数） | 配对在用户之间分布得越不均匀越高。0 表示每人一样多 |
| 通过硬条件的配对数 | 第 0、1 步之后剩下的配对数（引擎的排除规则会去掉没有名额的人等） |
| 分配后的配对数 | 第 7 步之后成立的配对数 |
| 达到最低阈值的配对数 | 双向分不低于最低阈值的配对数，也就是进入第 7 步分配的配对数 |
| 平均双向分 | 所有通过硬条件的配对的平均双向分 |
| 精排尝试、成功和回退的配对数 | 按报告所用的这批候选统计，一对算一次，成功数包括可复用的成功结果 |
| 分数与性格契合度的相关性 | 用隐藏特征计算契合度，再与双向分算 Pearson 相关。缺少隐藏特征、样本不足或任一序列为常数时无相关系数 |
| 每人可配异性数（最小、分位数、最大）、含未知硬条件的比例 | 描述池子本身的松紧，与算法无关 |

调参时的一般规律：最低阈值越高，进入分配的配对越少，覆盖率下降；阈值太低则大量勉强的配对会被分出去。α 越大越偏重结构化条件，越小越偏重文字语义。

## 5. 其他接口

- `revalidate(a, b, stage, dictionary, as_of)`：档案更新后，对进行中的配对重新做硬条件判断，返回 `keep`、`end_silently`（展示之前）或 `end_not_matched`（决定中）。双方已同意之后始终 `keep`。
- `compatible_count(user, pool, dictionary, as_of)` 和 `pool_is_small(count, params)`：池子反馈。先校验档案，再比较性别并统计双向通过的候选。不要求用户已经入池。
- `pool_ready(pool, params, dictionary, as_of)`：格式合法的男女各达到最低人数（默认各 100）之前，`MatchEngine.assign` 返回空列表。
