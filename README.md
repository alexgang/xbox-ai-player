# Xbox AI Player（Windows 11 / 跨平台 · Web 串流虚拟手柄 · 本地全自主 Bot / Gemini 双人合作）

通过 **Microsoft Edge / Chrome / Chromium 访问 `xbox.com/remoteplay` + 注入 W3C Standard Gamepad API**，在 **零采集卡、零内核驱动** 条件下控制 Xbox 主机：既可运行 **v5.0 零云端大模型本地全自主《土豆兄弟》Bot（推荐）**，也可接入 **Gemini 多模态大模型** 作为 **2P AI 队友**。

---

## 运行模式选择与多设备部署

| 模式 | 适用场景 | 核心文档 |
| :--- | :--- | :--- |
| **v5.0 本地 PC 零大模型 Bot（推荐）** | 任意 Windows / Linux / macOS 电脑直接跑《土豆兄弟》单人 & 2P/3P/4P 合作（`384×216` @ `25 Hz` OpenCV + 离线双语 `RapidOCR` + `SZMods-PotatoBot/build.gd` 构筑大脑，无需 NAS / Docker / API Key） | [docs/LOCAL_PC_SETUP.md](docs/LOCAL_PC_SETUP.md) |
| **Gemini 多模态云端合作模式** | 《双人成行》《胡闹厨房》《土豆兄弟》《真人快打》实时语音/文字指挥合作（需配置 `GEMINI_API_KEY`） | 本文下方说明 |
| **黑群晖 NAS（J1900 Docker）模式** | 低功耗 NAS 24h 容器托管 + noVNC 登录 + 手机控制台（`pip install .` 保持轻量镜像） | [docs/NAS_SYNOLOGY_J1900.md](docs/NAS_SYNOLOGY_J1900.md) |

### v5.0 本地 PC 三步快速部署（Windows）

```powershell
git clone https://github.com/alexgang/xbox-ai-player.git
cd xbox-ai-player
.\scripts\setup_windows.ps1
.\.venv\Scripts\python.exe scripts\run_local_windows.py
```

启动后访问 `http://127.0.0.1:8080` 查看雷达图、切换 Solo / 2P–4P 与调参。Linux/macOS 部署、代理参数、代码地图与回归测试详见 [docs/LOCAL_PC_SETUP.md](docs/LOCAL_PC_SETUP.md)；跨机器接手开发与 Phase 2/3 路线图详见 [docs/AGENT_HANDOFF.md](docs/AGENT_HANDOFF.md)；项目现状与演进规划详见 [docs/AUSTRA_REVIEW_SUMMARY.md](docs/AUSTRA_REVIEW_SUMMARY.md)。

---

## 核心特性

1. **零硬件双人本地合作（1P 人类 + 2P AI）**：
   - 你在电视前手握**真实 Xbox 实体手柄**直连主机（零延迟）；
   - AI 通过 PC 浏览器 `xbox.com/remoteplay` 登录**另一个微软账号**作为合作队友加入同一台 Xbox 主机。
2. **快慢双环异步抢占架构（专为实时动作游戏优化）**：
   - **60Hz 执行环**：平滑执行摇杆移动、视角转动与按键组合，推理期间不卡顿、不发呆；
   - **异步视觉决策环**：每次传入**前一瞬帧 + 当前帧（运动感知）**，并在分屏模式下额外附带 **AI 所在半屏放大视图**；支持 `urgent=true` 立即打断当前队列执行闪避/救援。
3. **实时人类队友指挥通道**：
   - 游玩时在终端直接输入中文或英文指令（例如 `过来帮我拉右边开关`、`先躲开别贪刀`、`过来救我`），下一轮推理立刻响应；
   - 支持 `/pause`、`/resume`、`/layout left|right|top|bottom|shared`、`/clear`、`/stop`。
4. **多重安全守护（Phase 1 可靠性增强）**：
   - 默认屏蔽 Xbox `GUIDE`（西瓜）键，防止 AI 误触商店/系统设置；
   - **锁存急停（Latched E-STOP）**：急停后普通按键 / Resume / Start 均不可自动解除，必须显式调用 Reset E-STOP（`POST /api/estop/reset`）并丢弃遗留动作；
   - **双重 Watchdog**：Python 端 `SafetyGuard`（`1.6s`）+ 浏览器端独立 JS Watchdog（`browser_watchdog_timeout_ms=800`，`getGamepads()` 轮询不刷新控制心跳），异常断开/阻塞自动回中所有摇杆与按键；
   - **浏览器启动与断线自愈**：原子化初始化与资源清理，支持异常后无重启重连（`POST /api/browser/open` / `POST /api/browser/reconnect`）与指数退避。

---

## 准备工作

### 1. Xbox 主机端设置（只需配置一次）
1. 按手柄 Xbox 键 → **个人资料与系统** → **设置** → **设备和连接** → **远程功能** → 勾选 **启用远程功能**。
2. **电源选项**设为 **睡眠（Sleep）**。
3. **双人合作账号准备**（避免抢控制权）：
   - 将你的主账号在该主机上设为 **我的常用 Xbox（Home Xbox）**（所有已购游戏与 XGP 库可免费共享给本机其他账号）。
   - 为 AI 准备一个**免费的微软副号**并添加到这台 Xbox 主机（同时在副号下启用远程功能），或反过来：AI 用主号连 Remote Play，你拿本地实体手柄切副号/Guest 加入。
4. 建议 Xbox 与 PC 在同一局域网下，尽量使用**有线网线**连接路由器以压低串流延迟。

### 2. Windows 11 PC 安装
```powershell
git clone <你的仓库或将 xbox-ai-player 目录复制到 Windows 11>
cd xbox-ai-player
.\scripts\setup_windows.ps1
```
编辑生成的 `.env`，填入你在 Google AI Studio 申请的 `GEMINI_API_KEY`。

---

## 三步快速上手

### 第 1 步：验证虚拟手柄注入（离线自检）
```powershell
.\.venv\Scripts\xbox-ai-player.exe test-pad
```
也可以加 `--online` 在 `https://hardwaretester.com/gamepad` 上亲眼确认页面识别到 `Xbox 360 Controller (XInput STANDARD GAMEPAD)`。

### 第 2 步：首次登录 AI 的 Xbox 账号并测试串流
```powershell
.\.venv\Scripts\xbox-ai-player.exe login
```
浏览器会以持久化配置打开 `https://www.xbox.com/remoteplay`（登录态会自动保存，以后无需重复登录）。登录 AI 账号并点击你的 Xbox 主机，确认画面正常显示后关闭窗口即可。

### 第 3 步：一键启动双人合作实战（已内置 4 款专属游戏预设）

先用 `-Demo` 离线脚本测试 Xbox 主机是否响应虚拟手柄（无需消耗 API 额度）：
```powershell
.\scripts\run_windows.ps1 -Preset it_takes_two -Demo
```

确认 AI 角色能动后，按你想玩的游戏直接一键启动 Gemini：

| 游戏 | 一键启动命令（Windows 11 PowerShell） | 默认视角 / 节奏 | 专属优化亮点 |
| :--- | :--- | :--- | :--- |
| **《双人成行》**<br>It Takes Two | `.\scripts\run_windows.ps1 -Preset it_takes_two` | `right` 左右分屏<br>`250ms` 节拍 | 精确映射 `A` 跳 / `X` 冲刺 / `B` 下砸 / `Y` 互动 / `LT+RT` 工具；强制空中保持摇杆防止掉崖；同时发送全屏队友图 + 右半屏高清图 |
| **《胡闹厨房》**<br>Overcooked / AYCE | `.\scripts\run_windows.ps1 -Preset overcooked -AiRole "Player 2 chef with blue ring"` | `shared` 同屏<br>`220ms` 节拍 | 禁用右摇杆；优先左上角最紧急订单；自动识别起火紧急灭火、洗盘子、不堵通道；支持随时打字分工（如“切番茄”、“洗碗”） |
| **《土豆兄弟》**<br>Brotato Co-op | `.\scripts\run_windows.ps1 -Preset brotato -AiRole "Player 2 potato"` | `shared` 同屏<br>`170ms` 高频 | **最适合 AI 实战！** 利用武器自动射击机制，战斗期专注高频左摇杆风筝走位、躲红叉刷怪点与弹幕、吃材料回血；波次结束自动逛商店升级点准备 |
| **《真人快打》**<br>Mortal Kombat 1/11 | `.\scripts\run_windows.ps1 -Preset mortal_kombat` | `shared` 同屏<br>`120ms` 极速 | 精确映射 `X`/`Y`/`A`/`B` 拳脚 + **`RT` 专用格挡** + `下+Y` 上勾拳防空 + `LB` 投技；60–140ms 紧凑微动作切片；支持打字切模式（如“多格挡陪我练连招” / “猛攻”） |

> 查看全部内置预设命令：`.\.venv\Scripts\xbox-ai-player.exe presets`
>
> **关于《真人快打》的延迟预期**：受云端 VLM 推理耗时（~300–600ms）限制，AI 无法像职业格斗选手那样做 3 帧确反，但能打出非常有趣、带距离拉扯/格挡/基础连段且听你指挥的休闲对练体验；而 **《土豆兄弟》《胡闹厨房》《双人成行》** 的整体合作顺畅度会显著更高！
>
> **模型选型建议**：
> - `gemini-3.5-flash-lite`（默认，`thinking=minimal`）：延迟最低、成本最低，最适合实时动作高频反应（推荐 4 款游戏默认使用）。
> - `gemini-3.8-flash`（`thinking=low`，代码会自动把 `minimal` 升级为 `low`）：适合《双人成行》复杂机关解谜阶段，推理更聪明。

---

## 合规与安全提示

- 请**仅在单机或本地双人合作游戏**中使用本工具，**切勿在多人在线竞技排位游戏中启用**，以免触发反作弊系统。
- 按 `Ctrl+C` 或在终端输入 `/stop` 会立刻触发急停并归零所有摇杆与按键。
