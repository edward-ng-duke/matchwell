# matchmaker（阶段一：核心库）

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
| `config/synth.yaml` | 虚拟用户的分布 |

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

虚拟用户池 `benchmarks/matching/pool.json`（400 人）由生成器按固定种子产生，可以随时重新生成，结果完全相同：

```bash
python -m matchmaker.synth --n 400 --seed 20261206 --as-of 2026-12-06 --out benchmarks/matching/pool.json
```

评测：

```bash
python -m matchmaker.bench.matching --matcher baseline --pool benchmarks/matching/pool.json --labels benchmarks/matching/label_sheet.csv --as-of 2026-12-06 --out reports/matching.json
```

| 指标 | 含义 |
|---|---|
| 硬条件违反数 | 输出的配对里违反任一方已确认硬条件（应用规则之后）的数量，必须为 0 |
| 前 3 名准确率 | 每个重点用户已标注的候选人中，算法排前 3 的人里标为"适合"的比例，再对重点用户取平均 |
| 排序一致性 | NDCG@5：增益 2^标注 − 1，折扣 log2(名次 + 1) |
| 覆盖率 | 池子里至少得到 1 个配对的用户比例 |
| 集中度 | 每人配对数的基尼系数，越大越集中在少数人身上 |

还没有人工标注时，前 3 名准确率和排序一致性显示"未标注"。目前只有基线 `baseline`（只做硬条件过滤，通过的配对分数都是 1.0，按名额分配）。阶段 2a 的正式匹配算法只要实现 `matchmaker.bench.matching.Matcher` 协议即可直接评分。

## 怎么标注

1. 打开 `benchmarks/matching/label_cards.md`，开头有标注说明。共 30 个重点用户（男女各半），每人 20 个候选人，所有候选人都已和重点用户双向通过硬条件。
2. 在 `benchmarks/matching/label_sheet.csv` 的 `label` 列填：2 = 适合，1 = 一般，0 = 不适合。判断标准是"如果我是红娘，会不会介绍这两个人认识"。拿不准可以留空，留空的行不计入指标。
3. 重新跑上面的评测命令，两个标注指标就会有数值。

重新导出标注表（例如换种子或换池子）：

```bash
python -m matchmaker.bench.matching --export-labels --pool benchmarks/matching/pool.json --as-of 2026-12-06 --seed 20261206 [--n-focus 30] [--per-focus 20]
```

输出写到池子文件同目录下的 `label_sheet.csv` 和 `label_cards.md`。如果 `label_sheet.csv` 里已经有人工标注，命令会拒绝覆盖。
