# 提取 benchmark 用例

每个 `cases/<类别>-NNN.yaml` 是一个静态用例：一段 agent 与用户的对话（`transcript`）、标准答案档案（`gold`，只用 `facts`、`preferences`、`rules`）、不许提取的陷阱项（`must_not_extract`），以及不计分的事实键（`unscored_facts`，所有用例都含 `nickname`、`occupation`）。

## 写用例的规则

1. 对话 6 到 20 轮，中文，像真人在手机上打字。agent 的话也写出来。
2. 标准答案必须能从对话里唯一确定。用户自始至终没给出数值的，标准答案里不写数值偏好，并加一条 `must_not_extract`。
3. 每条偏好和规则的 `quote` 必须是某一句用户原话的子串。
4. 每类至少一个用例含 `must_not_extract`。
5. 前后矛盾类：标准答案以用户最后确认的说法为准。
6. 拒绝回答类：对应事实为 `{status: declined}`。
7. 隐含信息类：推断出的事实 `confirmed: false`，除非对话里 agent 确认过。
8. 字典外需求类：标准答案里没有对应的结构化偏好，并用 `must_not_extract` 防止硬塞进不相干的字段。
9. `nickname` 和 `occupation` 放进 `unscored_facts`。

## 说法到条件的对应（写标准答案时统一用这些写法）

评分比较的是条件的含义，不是写法：选项类和是否类字段（enum、ordered_enum、district、bool）先换算成"满足它的取值集合"再比较，所以 `drinking != regularly` 与 `drinking <= socially` 算相同。数值和多选标签字段仍按 `(字段, 运算符, 值)` 比较。下表只是让标准答案的写法统一、便于阅读。

| 用户的说法 | 条件 |
|---|---|
| X 以下、X 以内、不超过 X、最多 X | `<= X` |
| X 以上、至少 X、不低于 X、X+ | `>= X` |
| X 到 Y 之间、X 到 Y 岁 | `between [X, Y]` |
| 只要某一个选项 | `== 选项` |
| 排除某一个选项（"不要离异的"） | `!= 选项` |
| 几个选项里任选（"徐汇或者静安"） | `in [选项…]` |
| 排除几个选项 | `not_in [选项…]` |
| 学历"本科以上" | `education >= bachelor` |
| 兴趣"喜欢 A 或 B" | `interests contains_any [A, B]` |
| 有房、有车、没孩子等 | 布尔字段 `== true/false` |
| 用户自己的年龄 | 换算成 `birth_year`（年龄 = as_of 年份 − 出生年份） |

硬软的判断以对话里的确认为准：用户说一定要、不能商量，或者 agent 用具体例子追问后仍然不接受的，是 `hard`；说最好、加分、可以商量，或者追问后愿意接受的，是 `soft`。软偏好的 `weight` 不计分。

条件规则：`when` 写触发条件，`then.target` 指向被修改的偏好。"放宽到多少"写成 `replace` 并给新值；"那就无所谓了"写成 `waive`；"那就不算硬性的了"写成 `downgrade`。
