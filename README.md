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

某个用例的模型输出不是合法 JSON（重试后仍失败）或形状不对时，记为提取失败，其余用例照常跑完。阶段 2b 的正式提取 agent 只要实现 `matchmaker.bench.extraction.Extractor` 协议即可直接评分。
