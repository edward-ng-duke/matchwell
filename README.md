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
