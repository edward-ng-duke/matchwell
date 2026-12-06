# 阶段 3c：手机网页 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 做出用户在手机浏览器里用的全部页面：登录、和 agent 聊天、我的档案、配对卡片和决定、约见面、见面反馈、设置。

**Architecture:** 单页应用，只和后端的 `/api` 通信，不含任何业务规则：现在该让用户做什么，全部由 `GET /api/me` 的 `todo` 和每个配对的 `status` 决定，网页只负责把它们显示出来并把用户的操作发回去。开发和测试时用一个按接口约定写的假后端（拦截网络请求），所以不需要等后端做完；最后一个任务再对着真的后端跑一遍。

**Tech Stack:** Node 24、Vite、React 19、TypeScript（严格模式）、React Router、TanStack Query、Vitest、Testing Library、MSW（假后端）、Playwright（最后的端到端测试）。样式用普通 CSS 文件加 CSS 变量，不引入组件库。代码放在仓库的 `web/` 目录。

**Spec:** `docs/superpowers/plans/2026-12-06-phase3-api-contract.md`（接口约定，必须逐条照做）和 `docs/2026-12-06-dating-app-prd.md` 第 8.2、11、12、14.3、15.2 节。

## Global Constraints

- 接口的地址、字段名、取值以接口约定为准。发现约定不够用或有矛盾时，不要自己改，在汇报里写明。
- 页面按手机设计：宽度 360 到 430 像素为主，桌面浏览器里居中显示、最大宽度 480 像素。所有可点的东西高度不小于 44 像素。
- 配对卡片上照片排在最前面，是用户最先看到的内容（产品决定）。
- 网页任何地方都不得显示：是谁拒绝的、拒绝原因、对方的择偶要求。这些后端本来就不会给，网页也不要自己推断或拼出来。
- "这次不了"这一版不问原因：只发 `{"decision": "no"}`，不显示原因选项（产品上还没定稿）。
- 对方的微信号只在接口返回了 `wechat` 时显示。
- 所有给用户看的文字是简体中文，语气像朋友，不用"用户""系统"这类词。
- token 存在 `localStorage`；任何接口返回 401 时清掉 token 并回到登录页。
- 不引入统计、埋点、第三方字体或任何会向外部发请求的东西。
- 不接真实模型，不创建密钥。只在本地提交，不推送。不改 `web/` 以外的任何文件（最后一个任务的 README 除外）。
- `npm run build`、`npm run typecheck`、`npm test` 三个都必须通过，没有类型错误和未处理的警告。

## Review Focus

1. **网络慢或断了**：发送聊天、提交决定时请求失败。期望：用户写的内容不丢，能看到一句明白的提示并可以重试；不会重复提交。（Task 3、Task 5）
2. **连点两次**："愿意见面""这次不了""提交"这些按钮在请求返回前不能再点。（Task 5、Task 6）
3. **状态在别处变了**：用户停在卡片页时配对超时结束，或对方先做了决定。期望：操作返回 409 时刷新并显示当前状态，不报错白屏。（Task 5）
4. **token 失效**：任何页面遇到 401 都回到登录页，登录后回到原来想去的页面。（Task 2）
5. **内容很长或为空**：很长的聊天消息、没有匹配点、没有"还不确定的地方"、对方只有一张照片、对话记录几十轮。期望：版面不破，空的部分不显示标题。（Task 3、Task 5）

---

## File Structure

```
web/
  package.json、tsconfig.json、vite.config.ts、index.html、playwright.config.ts
  src/
    main.tsx、App.tsx                 路由和全局外壳
    api/types.ts                      接口约定里所有请求和响应的类型
    api/client.ts                     request()、ApiError、token 存取
    api/hooks.ts                      每个接口一个查询或变更的 hook
    mocks/handlers.ts、mocks/db.ts    按接口约定写的假后端（开发和测试共用）
    mocks/browser.ts、mocks/server.ts
    pages/Login.tsx、Home.tsx、Chat.tsx、Profile.tsx、Matches.tsx、MatchCard.tsx、
          Availability.tsx、Feedback.tsx、Settings.tsx
    components/TabBar.tsx、PhotoStrip.tsx、PhotoUploader.tsx、Bubble.tsx、Countdown.tsx、
               Notice.tsx、Button.tsx
    lib/time.ts                       上海时区的日期和倒计时
    styles/tokens.css、base.css
    test/setup.ts、test/render.tsx
  e2e/flow.spec.ts
  README.md
```

路由：

| 路径 | 页面 | 说明 |
|---|---|---|
| `/login` | 登录 | 唯一不需要登录的页面 |
| `/` | 首页 | 按 `todo` 的第一项显示一张"现在要做的事"的卡片，点了去对应页面；没有待办时显示当前状态的一句话 |
| `/chat` | 和 agent 聊天 | |
| `/profile` | 我的档案 | 只读，底部有"想改的话，直接告诉我"的按钮去聊天 |
| `/matches` | 配对列表 | |
| `/matches/:id` | 配对卡片 | 按 `status` 显示不同的操作区 |
| `/matches/:id/availability` | 填空闲时间 | |
| `/matches/:id/feedback` | 见面反馈 | |
| `/settings` | 设置 | 暂停或恢复、退出登录、删除账号 |

底部固定四个标签：首页、聊天、配对、我的（档案和设置）。聊天和配对有待办时带一个小红点。

---

### Task 1: 工程骨架、接口类型、请求封装、假后端

**Files:**
- Create: `web/package.json` 等工程文件、`src/api/types.ts`、`client.ts`、`src/mocks/*`、`src/test/*`、`src/lib/time.ts`、`src/styles/*`
- Test: `web/src/api/client.test.ts`、`web/src/mocks/handlers.test.ts`、`web/src/lib/time.test.ts`

**Interfaces:**
- Produces：

```ts
// api/types.ts：和接口约定一一对应
export type Me = { user_id: string; nickname: string | null; stage: "onboarding" | "in_pool" | "paused" | "blocked";
                   photo_count: number; pool: "not_ready" | "waiting" | "matching"; todo: Todo[] };
export type Todo = { kind: "chat" | "photo" } | { kind: "decide" | "availability" | "confirm_plan" | "feedback"; match_id: string };
export type Message = { seq: number; role: "agent" | "user"; text: string; created_at: string };
export type MatchStatus = "deciding" | "waiting_other" | "availability" | "waiting_availability" | "confirm_plan"
                        | "waiting_plan" | "arranged" | "feedback" | "ended";
export type MatchSummary = { match_id: string; status: MatchStatus; other_nickname: string; deadline: string | null; result_text: string | null };
export type MatchCard = { match_id: string; status: MatchStatus; deadline: string | null;
                          other: { nickname: string; photos: string[] }; summary: string; match_points: string[];
                          uncertain: string[]; transcript: { speaker: "mine" | "theirs"; text: string }[];
                          plan: Plan | null; wechat: string | null; result_text: string | null };
// 其余类型（Photo、ProfileView、Plan、Slot、Meta、各请求体）同样照接口约定写全

// api/client.ts
export class ApiError extends Error { status: number; code: string }
export async function request<T>(method: string, path: string, body?: unknown): Promise<T>   // 自动带 token；204 返回 undefined
export const auth: { get(): string | null; set(t: string): void; clear(): void; onUnauthorized(cb: () => void): void }

// mocks/db.ts：假后端的内存状态和几个预设场景
export function resetMockDb(scenario?: "new_user" | "in_pool_waiting" | "deciding" | "both_yes" | "confirm_plan" | "arranged" | "feedback" | "ended"): void
```

假后端要实现接口约定里的每一个接口，包括错误：没带 token 返回 401；在错误的状态下操作返回 409；照片第 4 张返回 422。聊天的假回复：前几条按固定脚本走一段入池对话（问称呼、年龄、要求……），之后回"好的，我记下了"。配对的状态按接口约定里的表推进（例如 `deciding` 时 `decision: "yes"` → `waiting_other`；预设场景 `both_yes` 里直接是 `availability`）。

- [ ] **Step 1: 写失败的测试**

```ts
// client.test.ts
it("带上 token，并把错误响应变成 ApiError", async () => { /* 409 → e.status === 409 && e.code === "not_your_turn" */ });
it("401 时清掉 token 并调用 onUnauthorized 的回调", ...);
it("204 返回 undefined；网络失败时抛出 code 为 network 的 ApiError", ...);
// handlers.test.ts：对假后端逐个接口发请求，核对返回的形状和接口约定的例子一致（每个接口至少一个成功、一个失败）
it("deciding 场景里提交 yes 后状态变成 waiting_other，再提交返回 409", ...);
// time.test.ts
it("倒计时文字：47 小时 59 分 → “还剩 1 天 23 小时”；59 分 → “还剩 59 分钟”；已过 → “已到期”", ...);
it("未来 14 天的日期列表按上海时区算，从明天开始", ...);
```

- [ ] **Step 2: 运行确认失败** `cd web && npm test`
- [ ] **Step 3: 实现。** `package.json` 的脚本：`dev`（带假后端）、`dev:real`（把 `/api` 代理到 `http://localhost:8000`）、`build`、`typecheck`、`test`、`e2e`。`tokens.css` 定义颜色、字号、间距的变量（浅色为主，一个主色，一个警示色），其余样式都用这些变量。
- [ ] **Step 4: 运行确认通过**，`npm run typecheck`、`npm run build` 通过。
- [ ] **Step 5: 提交** `git commit -m "feat: 手机网页的工程骨架、接口类型和假后端"`

---

### Task 2: 登录、路由守卫、外壳、首页

**Files:**
- Create: `src/App.tsx`、`src/api/hooks.ts`、`pages/Login.tsx`、`pages/Home.tsx`、`components/TabBar.tsx`、`Button.tsx`、`Notice.tsx`
- Test: `pages/Login.test.tsx`、`pages/Home.test.tsx`、`App.test.tsx`

**Interfaces:**
- Produces：`hooks.ts` 里 `useMe()`、`useRequestCode()`、`useLogin()`、`useLogout()`；之后的任务往这个文件里加自己的 hook。`test/render.tsx` 导出 `renderApp(path, scenario)`：用假后端和内存路由渲染整个应用。

登录页：输入手机号（只能输数字，11 位、1 开头才能点"获取验证码"）→ 输入 6 位验证码 → 登录。获取验证码后按钮 60 秒内不能再点并显示倒数。页面下方一行小字说明会收集哪些信息、哪些会给对方看（PRD 14.3），文字由本任务写好。

首页按 `todo[0].kind` 显示一张卡片：

| `kind` | 卡片上的话 | 去哪 |
|---|---|---|
| `decide` | 有一位可能合适的人，来看看吧 | `/matches/:id` |
| `confirm_plan` | 见面的时间和地点有方案了，确认一下 | `/matches/:id` |
| `availability` | 你们都愿意见面，说说你什么时候有空 | `/matches/:id/availability` |
| `feedback` | 见面怎么样？花十秒钟告诉我 | `/matches/:id/feedback` |
| `chat` | 我有个问题想问你 | `/chat` |
| `photo` | 还差一张照片就可以开始了 | `/profile` |

没有待办时：`stage` 是 `onboarding` → "我们接着聊，聊完就可以开始匹配"（去聊天）；`pool` 是 `waiting` → "正在等更多人加入，匹配开始时会通知你"；`matching` → "正在帮你留意合适的人，有消息会告诉你"；`paused` → "匹配已暂停"（去设置）；`blocked` → 只显示一句说明，没有其他入口。

- [ ] **Step 1: 写失败的测试**

```tsx
it("手机号不合法时不能获取验证码；合法时请求一次并开始 60 秒倒数", ...);
it("验证码错误时显示提示并留在登录页", ...);
it("登录成功后进入首页，token 已保存", ...);
it("没登录访问 /matches 会去登录页，登录后回到 /matches", ...);
it("任何接口返回 401 都回到登录页", ...);
it.each(/* 上表六种 todo + 五种没有待办的状态 */)("首页显示对应的话并能点进去", ...);
it("blocked 的用户看不到底部标签", ...);
it("聊天或配对有待办时，对应的标签有红点", ...);
```

- [ ] **Step 2 到 4：** 运行确认失败、实现、运行确认通过。
- [ ] **Step 5: 提交** `git commit -m "feat: 登录、路由守卫、底部标签和首页"`

---

### Task 3: 和 agent 聊天

**Files:**
- Create: `pages/Chat.tsx`、`components/Bubble.tsx`
- Test: `pages/Chat.test.tsx`

**Interfaces:**
- Produces：`useChatHistory()`、`useSendMessage()`。

- 进入时加载全部历史，滚到最底。之后每 15 秒用 `after=<最后的 seq>` 取一次新消息（页面不可见时暂停），这样 agent 主动发来的问题和提醒能出现。
- 输入框在底部，随内容长高到最多 5 行；发送键在内容为空或全是空白时不可点；超过 2000 字时提示并不可发。回车换行，点发送键才发。
- 发送时：消息立刻以"发送中"的样子出现，输入框清空；成功后用返回的消息替换；失败时这条消息标成"没发出去，点一下重试"，内容不丢。请求进行中不能再发下一条，agent 的位置显示"正在输入"。
- agent 的消息里的换行要保留。很长的消息正常换行，不撑破版面。
- 手机键盘弹出时输入框不被挡住，消息列表仍能滚动。

- [ ] **Step 1: 写失败的测试**

```tsx
it("新用户进入时能看到 agent 的开场白", ...);
it("发送后先出现发送中的消息，随后出现 agent 的回复，输入框已清空", ...);
it("发送失败时消息保留并可以重试，重试成功后不重复出现", ...);
it("请求进行中发送键不可点", ...);
it("空白内容和超过 2000 字不能发送", ...);
it("轮询取到的新消息会追加到末尾，不重复", ...);
it("消息里的换行被保留；一条 3000 字的 agent 消息不产生横向滚动", ...);
```

- [ ] **Step 2 到 4：** 运行确认失败、实现、运行确认通过。
- [ ] **Step 5: 提交** `git commit -m "feat: 聊天页面"`

---

### Task 4: 我的档案和照片

**Files:**
- Create: `pages/Profile.tsx`、`components/PhotoUploader.tsx`、`PhotoStrip.tsx`
- Test: `pages/Profile.test.tsx`

**Interfaces:**
- Produces：`useProfile()`、`usePhotos()`、`useUploadPhoto()`、`useDeletePhoto()`。

- 照片区在最上面：最多 3 张，可以加、可以删（删之前问一句）。选图后在浏览器里先检查类型（JPEG、PNG）和大小（8 MB），不合格直接提示，不发请求。上传中显示进度占位。后端返回 422 时显示它给的说明。
- 下面分四块显示档案：关于我（事实和补充事实）、我在找（偏好、规则、自定义确认项）、两段文字。每条事实右边用一个小标签显示可见性："对方能看到""只用来匹配""先问我"。拒绝回答的显示"不愿透露"。还没确认的条目带"待确认"标签。
- "我想找什么样的人"这一段下面加一行小字："这段话只用来匹配，不会给对方看。"
- 档案为空（刚注册）时显示"我们还没聊过，先去聊聊吧"和去聊天的按钮。
- 底部固定一个按钮"想改什么，直接告诉我"，去聊天页。

- [ ] **Step 1: 写失败的测试**

```tsx
it("显示三种可见性的标签、不愿透露、待确认", ...);
it("我想找什么样的人下面有只用来匹配的说明", ...);
it("空档案显示去聊天的引导", ...);
it("上传成功后照片出现；第 4 张时没有添加入口", ...);
it("选了 PDF 或 9 MB 的图片时提示且不发请求", ...);
it("删除前要确认，确认后照片消失", ...);
it("上传失败显示后端的说明", ...);
```

- [ ] **Step 2 到 4：** 运行确认失败、实现、运行确认通过。
- [ ] **Step 5: 提交** `git commit -m "feat: 我的档案和照片"`

---

### Task 5: 配对列表、配对卡片和决定

**Files:**
- Create: `pages/Matches.tsx`、`pages/MatchCard.tsx`、`components/Countdown.tsx`
- Test: `pages/Matches.test.tsx`、`pages/MatchCard.test.tsx`

**Interfaces:**
- Produces：`useMatches()`、`useMatchCard(id)`、`useDecide(id)`、`useAnswerPlan(id)`。

配对列表：每行是对方昵称加一句状态。需要用户操作的排在上面并突出显示。没有任何配对时显示一句和首页一致的话。

| `status` | 列表里的话 |
|---|---|
| `deciding` | 等你决定 · 倒计时 |
| `waiting_other` | 等对方决定 |
| `availability` | 等你填空闲时间 |
| `waiting_availability`、`waiting_plan` | 等对方回复 |
| `confirm_plan` | 等你确认见面方案 |
| `arranged` | 已约好 |
| `feedback` | 见面怎么样？ |
| `ended` | `result_text` |

配对卡片从上到下：

1. 照片（可左右滑动，下方有位置小点；只有一张时没有小点）。
2. 昵称；`deciding` 时旁边是倒计时。
3. 总结。
4. "你们的共同点"：`match_points`，为空时整块不显示。
5. "还不确定的地方"：`uncertain`，为空时整块不显示。
6. "两位 agent 的对话"：默认折叠，显示轮数，点开后按 `mine` 在右、`theirs` 在左显示。
7. 操作区（固定在底部），按 `status`：

| `status` | 操作区 |
|---|---|
| `deciding` | 两个按钮："愿意见面"和"这次不了"。点"这次不了"先问一句"确定吗？对方不会知道是谁做的决定" |
| `waiting_other` | 一句话：你已经做了决定，等对方回复。对方决定后我会告诉你 |
| `availability` | 按钮"填一下我什么时候有空" |
| `waiting_availability`、`waiting_plan` | 一句等待的话 |
| `confirm_plan` | 显示方案（日期、时段、区），两个按钮："可以"和"换个时间" |
| `arranged` | 方案和对方的微信号（可一键复制）。`self_arranged` 时显示"你们的时间没对上，加个微信自己约吧"。下面一行安全提示：第一次见面选人多的公共场所，把行程告诉一位朋友 |
| `feedback` | 按钮"说说见面怎么样" |
| `ended` | `result_text`，没有照片、总结和对话 |

操作规则：按钮在请求返回前不可再点；成功后用返回的新状态刷新卡片和列表；返回 409 时提示"状态已经更新了"，并重新加载卡片；其他错误显示提示，按钮恢复可点。

- [ ] **Step 1: 写失败的测试**

```tsx
it("列表把需要我操作的排在前面，并显示对应的话", ...);
it("卡片里照片是第一个内容", () => { /* 在 DOM 顺序里，照片区域先于昵称、总结 */ });
it("没有共同点和不确定项时，这两块的标题都不出现", ...);
it("对话默认折叠，展开后我方在右、对方在左", ...);
it("点愿意见面：按钮变为不可点，成功后显示等待对方", ...);
it("点这次不了要先确认；确认后发送的请求体恰好是 {decision: 'no'}", ...);
it("连点两次只发一个请求", ...);
it("返回 409 时提示并重新加载，显示新的状态", ...);
it("confirm_plan 显示方案，点可以后进入等待", ...);
it("arranged 才显示微信号并可复制；之前的状态页面里没有微信号", ...);
it("ended 只显示结果的一句话", ...);
it("页面任何状态下都不出现“拒绝”“原因”字样", ...);
it("倒计时到期后显示已到期并重新加载卡片", ...);
```

- [ ] **Step 2 到 4：** 运行确认失败、实现、运行确认通过。
- [ ] **Step 5: 提交** `git commit -m "feat: 配对列表、配对卡片和决定"`

---

### Task 6: 填空闲时间、见面反馈、设置

**Files:**
- Create: `pages/Availability.tsx`、`pages/Feedback.tsx`、`pages/Settings.tsx`
- Test: 各自的 `.test.tsx`

**Interfaces:**
- Produces：`useMeta()`、`useSubmitAvailability(id)`、`useSubmitFeedback(id)`、`usePause()`、`useResume()`、`useDeleteAccount()`。

填空闲时间：
- 一张表：未来 14 天（从明天起）每天一行，上午、下午、晚上三个可点的格子，周末的行用浅色区分。
- 区：从 `GET /api/meta` 取上海的区，多选。
- 微信号：一个输入框，说明"确认见面后才会给对方看"。6 到 20 位，字母开头，只含字母、数字、下划线、减号。
- 至少选 1 个时间段、1 个区、填了合法的微信号才能提交。提交成功回到卡片页。

见面反馈：三个问题依次出现，都是点选。"见面了吗？"：见了、改期了（出现日期选择，只能选今天之后）、没见成。选"见了"才出现后两个："愿意再见吗？"（愿意、不了）、"对方和资料一致吗？"（一致、不太一致）。提交后显示一句感谢，并问"继续认识新的人，还是先暂停一下？"两个按钮：继续（回首页）、暂停（调用暂停接口后回首页）。

设置：
- 暂停或恢复匹配，说明"暂停后不会有新的配对，已经在进行的照常继续"。
- 退出登录。
- 删除账号：说明会删掉什么、进行中的配对会取消；要求输入"删除"两个字才能点确认。成功后清掉 token 回登录页。

- [ ] **Step 1: 写失败的测试**

```tsx
it("表格从明天开始共 14 行，点格子可选可取消", ...);
it("没选时间、没选区、微信号不合法时都不能提交", ...);
it("提交的请求体和接口约定一致", ...);
it("状态不对返回 409 时回到卡片页并提示", ...);
it("反馈：选没见成时只提交 met；选改期必须选日期；选见了要答完三个才能提交", ...);
it("反馈提交后可以选择暂停", ...);
it("暂停和恢复后页面显示相应的状态", ...);
it("删除账号必须输入“删除”才能确认，成功后回到登录页且 token 已清除", ...);
```

- [ ] **Step 2 到 4：** 运行确认失败、实现、运行确认通过。
- [ ] **Step 5: 提交** `git commit -m "feat: 填空闲时间、见面反馈和设置"`

---

### Task 7: 端到端测试、对接真后端、文档

**Files:**
- Create: `web/playwright.config.ts`、`web/e2e/flow.spec.ts`、`web/README.md`
- Modify: 仓库根目录的 `README.md`（加一小节说明 `web/` 怎么跑）

- [ ] **Step 1: 写端到端测试**（Playwright，手机尺寸 390×844，对着带假后端的开发服务器）

```ts
test("新用户：登录 → 聊天几轮 → 上传照片 → 首页显示等待匹配", ...);
test("决定中的配对：首页卡片 → 配对卡片（第一屏能看到照片）→ 愿意见面 → 等待对方", ...);
test("双方同意：填空闲时间 → 确认方案 → 看到微信号", ...);
test("见面反馈：三个问题 → 感谢 → 继续", ...);
test("每个页面在 360 和 430 两种宽度下没有横向滚动条", ...);
```

- [ ] **Step 2: 运行** `npm run e2e`，全部通过。每个页面截一张图存到 `web/e2e/screenshots/`（进 git，方便负责人看样子）。
- [ ] **Step 3: 对接真后端。** 如果后端（阶段 3b 的分支）已经能跑：按它 README 的办法在本地起服务，`npm run dev:real`，手工把上面的流程走一遍，把和接口约定不一致的地方逐条记进汇报。**不要为了迁就后端的偏差改网页，也不要改后端。** 后端还不能跑时跳过这一步，在汇报里写明没做。
- [ ] **Step 4: 写 `web/README.md`**：怎么装依赖、怎么起（假后端和真后端两种）、怎么跑测试、目录说明、怎么加一个新的预设场景。
- [ ] **Step 5: 全量验证并提交**

```bash
cd web && npm run typecheck && npm test && npm run build && npm run e2e
git commit -m "feat: 手机网页的端到端测试和文档"
```

---

## 完成标准

- `npm run typecheck`、`npm test`、`npm run build`、`npm run e2e` 全部通过。
- 接口约定里的每个接口在网页里都有调用，并且有测试。
- `web/e2e/screenshots/` 里有每个页面的截图。
- 汇报里列出：每个任务的提交号、接口约定里发现的问题、和计划不一致的地方及原因、没有验证的部分（一定包括是否对接过真后端）。
