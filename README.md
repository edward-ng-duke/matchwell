# Matchwell 申城有约（Python 包名 matchmaker）

上海精准匹配约会应用的核心 Python 库。阶段一只有内存里的计算：字段字典、档案数据模型、三值硬条件判断（含条件规则）、可替换的模型接入层、虚拟用户生成器，以及提取和匹配两套 benchmark。没有数据库，没有网页。

产品需求见 `docs/2026-12-06-dating-app-prd.md`，阶段一计划见 `docs/superpowers/plans/2026-12-06-phase1-core-foundation.md`。

## 安装

需要 Python 3.12 或更高版本。依赖装在项目自己的虚拟环境里：

```bash
python3.12 -m venv .venv
.venv/bin/pip install -e ".[dev]"
```

以下命令都假定已激活虚拟环境（`source .venv/bin/activate`）。

## 运行测试

```bash
pytest -v
```

测试不访问网络，也不需要任何密钥。

## 配置文件

| 文件 | 内容 |
|---|---|
| `config/field_dictionary.yaml` | 字段字典（PRD 7.2）。新增字段只改这里 |
| `config/params.yaml` | PRD 14.5 的可配置参数。写错键名会报错，删掉的键用默认值 |
| `config/models.yaml` | 模型提供方。密钥只从 `api_key_env` 指定的环境变量读取 |
| `config/synth/loose.yaml`、`config/synth/tight.yaml` | 虚拟用户的分布：宽松池、偏紧池（上线规模池也用偏紧的分布） |
| `config/synth/texts.yaml` | 虚拟用户文字描述的短语库，按隐藏性格特征的维度和档位组织 |

## 怎么跑提取 benchmark

用例在 `benchmarks/extraction/cases/`，每个 YAML 文件一个用例：一段 agent 和用户的对话、标准答案档案、不许提取的陷阱项（`must_not_extract`）。

```bash
# 用标准答案回显，检验评分工具本身：五项指标应全部为 1.00
python -m matchmaker.bench.extraction --extractor gold --cases benchmarks/extraction/cases --out reports/extraction.json

# 空提取器：看最差情况
python -m matchmaker.bench.extraction --extractor empty --cases benchmarks/extraction/cases --out reports/extraction.json

# 基线 LLM 提取器：--model 是 config/models.yaml 里 chat 下的名字，密钥放在对应的环境变量里
python -m matchmaker.bench.extraction --extractor baseline --model <名字> --cases benchmarks/extraction/cases --out reports/extraction.json
```

命令会打印中文表格，每项指标标明"达标"或"未达标"（标准见 PRD 13.1），并把完整报告写成 JSON。加 `--enforce` 时有指标未达标则退出码为 1，可用于持续集成。

| 指标 | 含义 | 标准 |
|---|---|---|
| 事实字段准确率 | 标准答案里的事实，提取出的状态、值、是否已确认都相同的比例（文本字段和 `unscored_facts` 不计） | ≥ 0.95 |
| 硬条件召回率 | 标准答案的硬条件中，提取结果里有内容相同且也是硬条件的比例 | ≥ 0.95 |
| 硬软分类准确率 | 内容相同的偏好对中，硬软一致的比例 | ≥ 0.90 |
| 条件规则准确率 | 标准答案的规则中被匹配到的比例 | ≥ 0.85 |
| 无编造率 | 1 − 编造项 ÷ 提取出的总项数；编造项是标准答案里找不到内容相同的项，或命中 `must_not_extract` | ≥ 0.98 |
| 陷阱命中数 | 全部用例里提取出了 `must_not_extract` 所列项的次数（整数） | = 0 |

"内容相同"比较的是条件的含义：选项类和是否类字段先换算成满足条件的取值集合再比较，数值和多选标签字段比较运算符和值。

某个用例的模型输出不是合法 JSON（重试后仍失败）或形状不对时，记为提取失败，其余用例照常跑完。阶段 2b 的正式提取 agent 只要实现 `matchmaker.bench.extraction.Extractor` 协议即可直接评分。

## 怎么跑匹配 benchmark

虚拟用户池有三种，放在 `benchmarks/matching/pools/`（PRD 13.2：参数要在三种池子上都表现稳定才采用）：

| 池子 | 人数 | 分布配置 | 特点 |
|---|---|---|---|
| `loose.json` | 400 | `config/synth/loose.yaml` | 条件宽松：每人 1 到 4 条硬条件，每人双向可配异性数的中位数约 55 |
| `tight.json` | 400 | `config/synth/tight.yaml` | 条件偏紧：每人 2 到 4 条硬条件、年龄窗口更窄、更多硬条件落在非必填字段；中位数在 15 到 25 之间，至少 30% 的通过配对含未知硬条件。人工标注只针对这个池子 |
| `launch.json` | 200（男女各 100） | `config/synth/tight.yaml` | 上线规模 |

每个虚拟用户有一组隐藏的性格特征：本人的 6 个维度（外向程度、计划性、事业心、顾家程度、爱冒险程度、情感表达，取值 -1 到 1），以及想要的对方在这 6 个维度上的取值（有的维度倾向相似，有的倾向互补，再加上个体差异）。"我是什么样的人"由本人特征生成，"我想找什么样的人"由想要的特征生成。特征先于档案生成，并轻微影响部分字段的分布（顾家程度影响是否想要孩子和关系目标，爱冒险程度影响户外类兴趣，外向程度影响社交类兴趣，事业心影响行业和收入），相关但不决定，强度在分布配置的 `trait_links` 里。文字不会与本人的结构化事实或硬条件直接矛盾：可能矛盾的措辞在 `config/synth/texts.yaml` 的 `conflicts` 里标明，生成时跳过（有测试逐人检查）。隐藏特征不进档案，另存为池子旁边的 `<池名>.traits.json`（用户 id → `{"self": {...}, "wanted": {...}}`），只供 benchmark 分析使用；`src/matchmaker/` 里除 `synth` 和 `bench` 之外的代码不得读取它（有测试检查）。

三种池子都由生成器按固定种子产生，可以随时重新生成，结果完全相同（有测试检查提交的文件与重新生成的一致）：

```bash
python -m matchmaker.synth --n 400 --seed 20261206 --as-of 2026-12-06 --config config/synth/loose.yaml --out benchmarks/matching/pools/loose.json
python -m matchmaker.synth --n 400 --seed 20261206 --as-of 2026-12-06 --config config/synth/tight.yaml --out benchmarks/matching/pools/tight.json
python -m matchmaker.synth --n 200 --seed 20261206 --as-of 2026-12-06 --config config/synth/tight.yaml --out benchmarks/matching/pools/launch.json
```

每条命令同时在输出文件旁边写 `<池名>.traits.json`。

评测（`--labels` 只对 tight 池给；其他池子不给，两个标注指标显示"未标注"；误把标注表用在别的池子上时显示"标注表与池子不匹配"）：

```bash
python -m matchmaker.bench.matching --matcher baseline --pool benchmarks/matching/pools/tight.json --labels benchmarks/matching/label_sheet.csv --as-of 2026-12-06 --out reports/matching-tight.json
python -m matchmaker.bench.matching --matcher baseline --pool benchmarks/matching/pools/loose.json --as-of 2026-12-06 --out reports/matching-loose.json
python -m matchmaker.bench.matching --matcher baseline --pool benchmarks/matching/pools/launch.json --as-of 2026-12-06 --out reports/matching-launch.json
```

| 指标 | 含义 |
|---|---|
| 硬条件违反数 | 输出的配对里违反任一方已确认硬条件（应用规则之后）或不符合资格（同性、不在池中）的数量，必须为 0 |
| 前 3 名准确率 | 每个重点用户已标注的候选人中，算法排前 3 的人里标为"适合"的比例，再对重点用户取平均 |
| 排序一致性 | NDCG@5：增益 2^标注 − 1，折扣 log2(名次 + 1) |
| 覆盖率 | 池子里至少得到 1 个配对的用户比例 |
| 集中度 | 每人配对数的基尼系数，越大越集中在少数人身上 |
| 被排除的档案数 | 没通过格式校验、不参与匹配的档案数（PRD 9.5），报告里列出这些 id |
| 每人可配异性数 | 每个人双向通过硬条件的异性人数的最小、10 分位、中位数、90 分位、最大，反映池子的松紧 |
| 含未知硬条件的配对比例 | 双向通过硬条件的配对中，至少有一条硬条件因信息未知而暂时放行的比例 |

还没有人工标注时，前 3 名准确率和排序一致性显示"未标注"。目前只有基线 `baseline`（只做硬条件过滤，通过的配对分数都是 1.0，按名额分配）。阶段 2a 的正式匹配算法只要实现 `matchmaker.bench.matching.Matcher` 协议即可直接评分。

## 怎么标注

1. 打开 `benchmarks/matching/label_cards.md`，开头有标注说明。卡片取自偏紧池 `tight.json`：共 30 个重点用户（男女各半），每人最多 20 个候选人，所有候选人都已和重点用户双向通过硬条件。卡片里只有档案内容和两段文字，没有隐藏特征。
2. 在 `benchmarks/matching/label_sheet.csv` 的 `label` 列填：2 = 适合，1 = 一般，0 = 不适合。判断标准是"如果我是红娘，会不会介绍这两个人认识"。拿不准可以留空，留空的行不计入指标。
3. 重新跑上面 tight 池的评测命令，两个标注指标就会有数值。

重新导出标注表（例如换种子）：

```bash
python -m matchmaker.bench.matching --export-labels --pool benchmarks/matching/pools/tight.json --label-dir benchmarks/matching --as-of 2026-12-06 --seed 20261206 [--n-focus 30] [--per-focus 20]
```

输出写到 `--label-dir` 指定的目录（不给时是池子文件所在目录）下的 `label_sheet.csv`、`label_cards.md` 和 `label_sheet.meta.json`。meta 记录池子文件名和池子内容的哈希；评测时如果 `--labels` 对应的 meta 与 `--pool` 的哈希不一致，或者没有 meta，两个标注指标不计算，显示"标注表与池子不匹配"，其余指标照常输出，退出码不变。如果 `label_sheet.csv` 里已经有人工标注，命令会拒绝覆盖。
