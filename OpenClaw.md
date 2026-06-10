
# OpenClaw + Skills：AI 检测助理

> [!summary] 核心定位
> OpenClaw 在 AI 质检项目里不是直接做模型训练的框架，而是把已有的 Python 检测能力封装成可被 Agent 调用的 Skill，让 AI 能理解自然语言请求、选择工具、拼参数、执行脚本并解释结果。

## 1. OpenClaw 的作用

- 把 `YOLO`、`VLM` 等检测脚本变成 Agent 可调用的技能。
- 让用户可以用自然语言触发检测任务，而不是手写命令行。
- 支持网页聊天、飞书机器人、WebSocket API 等入口。
- 适合做“AI 检测助理”：AI 负责调度，Python 脚本负责真实检测。

> [!quote] 一句话理解
> OpenClaw 是调度层，Skill 是工具接口，真正的业务逻辑仍然在脚本和模型里。

---

## 2. 安装前置要求

| 组件 | 作用 | 验证命令 |
|---|---|---|
| Node.js | 运行 OpenClaw 与 npm 包管理 | `node -v` |
| npm | 安装依赖与插件 | `npm -v` |
| Git for Windows | 提供 Git 与 Git Bash | `git --version` |
| Git Bash | 执行 `.sh` 构建脚本 | `bash --version` |
| PowerShell | 执行 Windows 安装命令 | `$PSVersionTable` |

> [!note] Git Bash 的作用
> OpenClaw 的构建脚本包含 Bash 脚本，Windows 下需要将 npm 的 `script-shell` 指向 Git Bash。

---

## 3. 源码安装步骤

```bash
git clone https://github.com/openclaw/openclaw.git
cd openclaw
npm config set script-shell "C:\\Program Files\\Git\\bin\\bash.exe"
npm install
npm run build
npm link
```

启动初始化配置：

```bash
openclaw setup
```

建议配置：

- `Security`：选择 Yes，确认理解安全警告。
- `Port`：`18789`。
- `Bind`：`Loopback (127.0.0.1)`，仅本地访问。
- `Auth`：`Token`，自动生成令牌。

---

## 4. 运行与使用

启动 Gateway：

```bash
openclaw gateway
```

看到下面信息表示启动成功：

```text
listening on ws://127.0.0.1:18789
```

使用入口：

- Control UI：在网页聊天界面中直接对话。
- 飞书：在飞书群组中 @机器人发送任务。
- API：通过 WebSocket `ws://127.0.0.1:18789` 调用。

---

## 5. 模型与环境变量配置

配置文件位置：

```text
C:\Users\{用户名}\.openclaw\openclaw.json
```

DashScope / 阿里云百炼可走 OpenAI 兼容接口，模型 ID 推荐使用 `provider/model` 格式。

PowerShell 环境变量示例：

```powershell
$env:OPENAI_API_KEY="sk-你的API_KEY"
$env:OPENAI_BASE_URL="https://dashscope.aliyuncs.com/compatible-mode/v1"
$env:OPENCLAW_PROVIDER="openai"
```

`.env` 加载优先级：

1. 当前工作目录下的 `.env`。
2. 全局 `~/.openclaw/.env`。

> [!warning] 常见坑
> 如果页面提示 API Key Error，优先检查当前启动 Gateway 的目录、`.env` 位置、API Key 是否有效，以及模型是否已在 DashScope 控制台授权。

---

## 6. Control UI 与飞书集成

如果出现 `Control UI assets missing`：

```bash
cd ui
npm install
npm run build
```

飞书后台需要配置：

- 开启机器人能力。
- 订阅方式设置为长连接接收事件。
- 配置 App ID、App Secret 等凭证。

如果安装插件时出现 `spawn npm ENOENT`，可以手动全局安装对应插件。

---

## 7. 配置目录结构

```text
C:\Users\{用户名}\.openclaw\
├── openclaw.json       # 主配置文件
├── .env                # 环境变量
├── workspace/
│   └── skills/         # 工作区技能
└── logs/               # 日志
```

常见问题速查：

| 问题 | 解决 |
|---|---|
| `openclaw` 命令未识别 | 确保运行了 `npm link` |
| `spawn npm ENOENT` | 手动全局安装插件 |
| `Control UI assets missing` | 进入 `ui` 目录运行 `npm install` + `npm run build` |
| `agents.defaults.model: Invalid input` | 检查模型 ID 是否为 `provider/model` 格式 |
| `JSON5 parse failed` | 检查配置文件逗号、括号、引号 |
| `HTTP 403 forbidden` | API Key 无效或模型未授权，检查 DashScope 控制台 |

---

## 8. AI 质检技能设计

基于 `detection_engine.py` 创建两个 Skill：

```text
skills/
├── yolo-detect/
│   ├── SKILL.md
│   └── scripts/detect.py
└── vlm-detect/
    ├── SKILL.md
    └── scripts/detect.py
```

两个技能共享同一套 `detection_engine.py` 底层代码，通过 `.env` 中的 `AI_INSPECT_DIR` 定位项目目录。

---

## 9. yolo-detect 技能

- 功能：使用 YOLOv12 模型检测钢铁表面 6 种缺陷。
- 前置：项目目录下存在训练好的模型文件 `models/best.pt`。
- 特点：速度快、适合产线实时检测。

调用示例：

```bash
python skills/yolo-detect/scripts/detect.py <图片路径> --conf 0.25
```

`SKILL.md` 需要说明：

- `name`：技能名。
- `description`：什么时候应该调用这个技能。
- 参数：图片路径、置信度阈值、保存路径等。
- 输出：JSON 结果、标注图路径、检测框信息。

---

## 10. vlm-detect 技能

- 功能：使用 Qwen3-VL 分析钢铁表面图片，返回缺陷类型、边界框坐标和自然语言描述。
- 前置：已设置 `DASHSCOPE_API_KEY`。
- 特点：可解释性强，适合复杂缺陷分析、复审和新场景验证。

调用示例：

```bash
python skills/vlm-detect/scripts/detect.py <图片路径> --model qwen3-vl-plus
```

---

## 11. 两个技能对比

| 维度 | `yolo-detect` | `vlm-detect` |
|---|---|---|
| 用途 | 精确目标检测，框 + 类别 + 置信度 | 视觉定位 + 自然语言描述 |
| 检测模型 | YOLOv12，本地 `best.pt` | Qwen3-VL，DashScope API |
| 核心依赖 | `ultralytics`、`pillow` | `openai`、`pillow` |
| 推理速度 | 约 0.1 秒 | 约 20 秒 |
| 脚本参数 | 图片路径 + 置信度阈值 | 图片路径 + 模型名称 |
| 超时设置 | 60s | 120s |
| 输出特点 | 精确置信度分数 | 额外输出缺陷描述文本 |
| 坐标格式 | 直接像素坐标 | `0-1000` 归一化，需转换 |
| 适用场景 | 生产线实时检测 | 复杂缺陷分析、对比验证 |

---

## 12. 技能匹配机制

- 技能匹配不是简单关键词匹配，而是依赖 LLM 的语义理解能力。
- Gateway 启动时读取 Agent 配置中的 `skills` 列表。
- 每个 `SKILL.md` 的 `description` 会注入到 System Prompt。
- LLM 根据用户请求判断应该调用哪个 Skill。
- Skill 脚本负责真正执行任务，AI 负责理解、调度、拼参数和解释结果。

> [!tip] 写好 `description`
> `description` 要写清楚“什么时候用、能做什么、输入是什么、输出是什么”。它越清楚，LLM 越容易稳定选中正确技能。

---

## 13. 部署步骤

1. 将项目中的 `.openclaw` 文件夹复制到 `C:\Users\<用户名>\.openclaw`。
2. 确认 `.env` 中的 `AI_INSPECT_DIR` 指向 AI 质检项目目录。
3. 确认 `DASHSCOPE_API_KEY` 已设置，VLM 技能需要。
4. 在 `openclaw.json` 中注册 `yolo-detect` 与 `vlm-detect`。
5. 启动 Gateway。
6. 通过自然语言对话测试技能是否能被正确调用。

---

## 14. 技能看不到怎么办

技能加载优先级：

```text
extra < bundled < managed < agents-skills < workspace
```

排查顺序：

- 检查技能目录是否在 `workspace/skills/`。
- 检查 `openclaw.json` 是否注册了对应技能。
- 检查 `SKILL.md` 的 `description` 是否清晰。
- 检查脚本路径、模型路径、环境变量是否正确。
- 重启 Gateway，让配置重新加载。

---

## 15. 使用示例

```text
帮我检测这张图片有没有缺陷：D:\...\yolo-cases\steel_data\train\images\0.jpg
```

```text
用大模型分析一下 D:\...\yolo-cases\steel_data\train\images\0.jpg 有什么问题
```

```text
对比 YOLO 和 VLM 检测 D:\...\yolo-cases\steel_data\train\images\0.jpg 的结果
```

---

## 16. 如何新增一个 Skill

1. 创建技能目录和脚本。

```text
skills/
└── stock-screener/
    ├── SKILL.md
    └── scripts/run.py
```

2. 编写 `SKILL.md`。

```yaml
name: vlm-detect
description: "大模型/VLM/多模态缺陷检测..."
metadata:
  timeout: 120
```

3. 注册到 `openclaw.json`。

```json
"skills": ["yolo-detect", "vlm-detect"]
```

---

## 17. OpenClaw 面试题

### Q1：OpenClaw 在 AI 质检项目中解决什么问题？

OpenClaw 解决的是“工具调度”和“自然语言入口”问题。YOLO、VLM 负责检测，OpenClaw 负责把检测脚本封装成 Skill，让用户可以通过自然语言触发检测、复审、对比等任务。

### Q2：OpenClaw 和直接写一个 Gradio 工作台有什么区别？

Gradio 是固定界面入口，适合人工操作；OpenClaw 是 Agent 调度入口，适合自然语言调用多个工具。二者可以互补：Gradio 面向质检员，OpenClaw 面向自动化助理或企业协同入口。

### Q3：Skill 的本质是什么？

Skill 本质是“给 LLM 使用的工具说明书 + 可执行脚本”。`SKILL.md` 告诉模型什么时候调用、怎么调用；脚本负责真正执行业务逻辑。

### Q4：为什么 `SKILL.md` 的 `description` 很重要？

因为 OpenClaw 的技能选择依赖 LLM 对 `description` 的语义理解。描述越明确，模型越容易在正确场景调用正确技能，减少误触发。

### Q5：`yolo-detect` 和 `vlm-detect` 如何分工？

`yolo-detect` 适合产线实时检测，速度快、定位稳定；`vlm-detect` 适合复杂缺陷解释、人工复审和新场景验证，但速度慢、成本高。

### Q6：为什么说 AI 在 OpenClaw 中是“调度员”？

因为 AI 不直接完成缺陷检测算法本身，而是理解用户意图，选择合适 Skill，拼装参数，执行脚本，再把 JSON 或图像结果解释成人能理解的语言。

### Q7：技能看不到时怎么排查？

先检查技能是否放在 `workspace/skills/`，再检查 `openclaw.json` 是否注册，随后检查 `SKILL.md` 格式、`description`、环境变量、脚本路径，最后重启 Gateway。

### Q8：OpenClaw 接入企业 IM 的价值是什么？

它可以把检测能力接入飞书等协作工具，让质检人员直接在群聊中上传图片或发路径完成检测，减少切换系统的成本，也方便沉淀审核记录与复盘流程。

---

## 18. 复习卡片

- OpenClaw = Agent 调度层。
- Skill = `SKILL.md` + 可执行脚本。
- `description` = LLM 选择技能的关键依据。
- YOLO Skill 负责快速精确检测。
- VLM Skill 负责解释、复审、新缺陷验证。
- Gradio 偏固定界面，OpenClaw 偏自然语言工具调度。
- 真正的业务逻辑不要写进 Prompt，应该沉到 Python 脚本里。
