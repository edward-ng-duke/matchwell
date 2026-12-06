# 阶段三接口约定（后端 3b 和手机网页 3c 共用）

这份文件是后端和网页之间唯一的约定。3b 按它实现，3c 按它调用。任何一方发现需要改动，先改这份文件并在汇报里写明，不要各改各的。

## 通用

- 地址前缀 `/api`，请求和响应都是 JSON（上传照片除外），UTF-8。
- 登录后每个请求带 `Authorization: Bearer <token>`。没带或失效返回 401。
- 时间一律是带时区的 ISO 8601 字符串（`2026-12-06T20:00:00+08:00`），日期是 `YYYY-MM-DD`。
- 出错时返回对应的 HTTP 状态码和：

```json
{"error": {"code": "not_your_turn", "message": "给用户看的中文说明"}}
```

| 状态码 | `code` | 含义 |
|---|---|---|
| 400 | `bad_request` | 参数格式不对 |
| 401 | `unauthorized` | 没登录或登录失效 |
| 403 | `blocked` | 账号已停用（如未满 18 周岁） |
| 404 | `not_found` | 没有这个资源，或不属于当前用户 |
| 409 | `not_your_turn` | 现在不能做这个操作（例如这个配对不在"决定中"） |
| 422 | `invalid` | 内容不合法（如照片超过 3 张、手机号格式不对） |
| 429 | `too_many` | 太频繁 |

## 登录

| 接口 | 请求 | 响应 |
|---|---|---|
| `POST /api/auth/code` | `{"phone": "13800000000"}` | 204。开发模式下验证码固定为 `000000`，不发短信 |
| `POST /api/auth/login` | `{"phone": "...", "code": "000000"}` | `{"token": "...", "user_id": "u_..."}`。手机号第一次登录时自动建账号 |
| `POST /api/auth/logout` | 无 | 204 |

## 我

`GET /api/me`

```json
{
  "user_id": "u_1",
  "nickname": "小林",
  "stage": "onboarding",
  "photo_count": 1,
  "pool": "not_ready",
  "todo": [{"kind": "decide", "match_id": "m_7"}]
}
```

- `stage`：`onboarding`（还在和 agent 聊）、`in_pool`、`paused`、`blocked`。
- `pool`：`not_ready`（还没入池）、`waiting`（已入池，池子人数还不够，没开始匹配）、`matching`。
- `todo`：现在需要用户做的事，按紧急程度排。`kind` 取值：`chat`（agent 有问题在等回答）、`photo`（需要上传照片）、`decide`、`availability`、`confirm_plan`、`feedback`。除 `chat`、`photo` 外都带 `match_id`。网页用它决定首页显示什么。

| 接口 | 作用 |
|---|---|
| `POST /api/me/pause`、`POST /api/me/resume` | 暂停、恢复匹配，返回同 `GET /api/me` |
| `DELETE /api/me` | 删除账号和全部数据，204。之后 token 失效 |

## 和 agent 聊天

| 接口 | 请求 | 响应 |
|---|---|---|
| `GET /api/chat?after=<seq>` | `after` 可省略 | `{"messages": [Message]}`，按 `seq` 升序。新用户第一次调用时已经有 agent 的开场白 |
| `POST /api/chat` | `{"text": "……"}`，1 到 2000 字 | `{"messages": [Message]}`：用户这一条和 agent 随后的一条或多条 |

```json
{"seq": 12, "role": "agent", "text": "……", "created_at": "2026-12-06T20:00:00+08:00"}
```

`role` 是 `agent` 或 `user`。系统的提醒（"有新的配对可以看了"）也以 `agent` 的消息出现。

## 照片

| 接口 | 请求 | 响应 |
|---|---|---|
| `GET /api/photos` | | `{"photos": [{"id": "p_1", "url": "/api/photo/p_1?exp=...&sig=..."}]}` |
| `POST /api/photos` | `multipart/form-data`，字段名 `file`；JPEG 或 PNG，不超过 8 MB；最多 3 张 | 新增的那一张，同上 |
| `DELETE /api/photos/{id}` | | 204 |
| `GET /api/photo/{id}?exp=&sig=` | 不需要登录，链接 1 小时内有效 | 图片本身 |

## 我的档案（只读）

`GET /api/profile`

```json
{
  "facts": [{"field": "height_cm", "label": "身高", "text": "178 厘米", "status": "known", "visibility": "sayable", "confirmed": true}],
  "extra_facts": [{"topic": "出差", "text": "每月有一半时间出差", "visibility": "match_only", "confirmed": true}],
  "preferences": [{"id": "p1", "text": "对方 30 岁以下", "strength": "hard", "confirmed": true}],
  "rules": [{"id": "r1", "text": "对方资产 1000 万以上时，年龄放宽到 45 岁", "confirmed": true}],
  "custom_checks": [{"id": "c1", "text": "他介意我经常出差吗", "confirmed": true}],
  "texts": {"self_description": "……", "ideal_partner": "……"}
}
```

- `status`：`known` 或 `declined`（这时 `text` 是"不愿透露"）。`visibility`：`sayable`、`match_only`、`ask_first`。
- 修改都通过和 agent 聊天完成，这一版没有直接修改档案的接口。

## 配对

`GET /api/matches` 返回当前用户看得到的配对，最新的在前。展示之前的配对（agent 还在了解）不出现。

```json
{"matches": [{"match_id": "m_7", "status": "deciding", "other_nickname": "阿哲", "deadline": "2026-12-08T20:00:00+08:00", "result_text": null}]}
```

`status`（从用户自己的角度）：

| `status` | 含义 | 用户能做的 |
|---|---|---|
| `deciding` | 等你决定。同一时间最多一个 | `decision` |
| `waiting_other` | 你已决定，等对方 | 无 |
| `availability` | 双方都愿意，等你填空闲时间 | `availability` |
| `waiting_availability` | 你已填，等对方 | 无 |
| `confirm_plan` | 有见面方案，等你确认 | `plan` |
| `waiting_plan` | 你已确认，等对方 | 无 |
| `arranged` | 已约好，或已交换微信请两人自己约 | 无 |
| `feedback` | 见面日已过，等你反馈 | `feedback` |
| `ended` | 结束。`result_text` 是给用户看的一句话 | 无 |

`GET /api/matches/{id}` 返回卡片。照片排在最前面（产品决定：照片是卡片上最先看到的内容）。

```json
{
  "match_id": "m_7",
  "status": "deciding",
  "deadline": "2026-12-08T20:00:00+08:00",
  "other": {"nickname": "阿哲", "photos": ["/api/photo/p_9?exp=...&sig=..."]},
  "summary": "……",
  "match_points": ["你们都养宠物", "你们都喜欢徒步"],
  "uncertain": ["还没问到 TA 对将来要不要孩子的想法"],
  "transcript": [{"speaker": "mine", "text": "……"}, {"speaker": "theirs", "text": "……"}],
  "plan": null,
  "wechat": null,
  "result_text": null
}
```

- `plan`：有见面方案后是 `{"date": "2026-12-13", "period": "afternoon", "district": "徐汇", "self_arranged": false}`。两轮都对不上、改为自己约时 `self_arranged` 为 `true`，`date`、`period`、`district` 为 `null`。
- `wechat`：对方的微信号，只在 `status` 为 `arranged` 或之后才有值。

| 接口 | 请求 | 响应 |
|---|---|---|
| `POST /api/matches/{id}/decision` | `{"decision": "yes"}` 或 `{"decision": "no", "reason": "looks", "note": "……"}` | `{"status": "..."}`（新的状态） |
| `POST /api/matches/{id}/availability` | `{"slots": [{"date": "2026-12-13", "period": "afternoon"}], "districts": ["徐汇", "静安"], "wechat_id": "abc123"}` | `{"status": "..."}` |
| `POST /api/matches/{id}/plan` | `{"accept": true}` | `{"status": "..."}` |
| `POST /api/matches/{id}/feedback` | `{"met": "yes", "meet_again": true, "as_described": true}`；`met` 取 `yes`、`rescheduled`（要带 `new_date`）、`no`；`met` 不是 `yes` 时另外两项省略 | `{"status": "..."}` |

- `reason` 和 `note` 都可以省略。`reason` 取值：`looks`（外形不是我喜欢的类型）、`conditions`（条件不太合适）、`conversation`（看完对话感觉不对）、`unsure`（说不上来）。拒绝原因永远不给对方看。**怎么收集拒绝原因产品上还没定稿（PRD 第 18 节），后端先存，网页这一版不显示这组选项。**
- `slots`：未来 14 天内，`period` 取 `morning`、`afternoon`、`evening`，至少 1 个。`districts`：上海的区，至少 1 个，取值来自 `GET /api/meta`。
- 不在对应状态时调用返回 409 `not_your_turn`。

## 其他

`GET /api/meta`（不需要登录）：`{"districts": ["黄浦", "徐汇", ...], "periods": [{"key": "morning", "label": "上午"}, ...], "max_photos": 3}`
