# Xbox AI Player — 跨机器开发与调试交接指南（Phase 1.1 → Phase 2 / 3）

本文档面向在**新 PC 设备**上接手开发与调试的工程师 / AI Coding Agent，提供零本机耦合的一键环境拉起、当前基线说明、架构与可靠性契约，以及后续 **Phase 2.0 → 2.1 → 2.2 → 2.3 → Phase 3** 的分阶段开发路线图。

---

## 1. 项目现状与当前基线

- **公开仓库**：`https://github.com/alexgang/xbox-ai-player.git`（分支 `main`）
- **当前基线**：**Phase 1.1**（`6215844`），自动化回归测试 **`90/90` 全绿**，无新增第三方依赖。

| Commit | 阶段 | 核心内容 | 测试基线 |
| :--- | :--- | :--- | :--- |
| `d3f4ca6` | **v5.0 Native PC** | 脱离 NAS/Docker，本地 PC `384×216` @ `25 Hz` OpenCV + 离线双语 `RapidOCR` + `SZMods-PotatoBot/build.gd` 构筑大脑 + 2P/3P/4P 合作 | `61/61` |
| `4749c02` | **公开仓同步** | 仓库公开，文档统一为 HTTPS 克隆 | 同上 |
| `679bede` | **Phase 1** | Latched E-STOP 锁存、Browser Session 原子初始化与异常恢复、浏览器端独立 JS Watchdog（`browser_watchdog_timeout_ms=800`） | `80/80`（含真实 Chromium E2E） |
| `6215844` | **Phase 1.1（当前）** | Control Generation 控制代次、Fail-Closed E-STOP 解锁（HTTP 503）、`BaseException` 取消安全清理、增量防溢出退避、UI 拆分 Open/Reconnect、重连清旧帧与会话缓存、决策过期保护 | **`90/90`**（含全部可靠性专项回归） |

---

## 2. 新 PC 一键拉取、安装与基线验证

### Windows 11 / 10（PowerShell 5.1）
前提：已安装 Python 3.10–3.12（勾选 `Add Python to PATH`）和 Git。

```powershell
git clone https://github.com/alexgang/xbox-ai-player.git
cd xbox-ai-player
.\scripts\setup_windows.ps1
.\.venv\Scripts\playwright.exe install chromium
.\.venv\Scripts\pytest.exe -v
```

### Linux / macOS
```bash
git clone https://github.com/alexgang/xbox-ai-player.git
cd xbox-ai-player
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -e ".[local,dev]"
playwright install chromium
pytest -v
```

> **推送权限说明**：`https://github.com/alexgang/xbox-ai-player.git` 匿名仅支持拉取；若需在目标 PC 上直接提交推送，请先执行 `gh auth login` 或配置 GitHub SSH Key。

---

## 3. 7 条工程与安全红线

1. **公开仓零敏感信息**：严禁向 Git 提交任何密码、API Key、Token、Cookie、个人邮箱、本机绝对路径或内网 IP；每次提交前扫描 `git diff --cached`；勿强行提交 `.gitignore` 中的运行时产物与临时脚本。
2. **保持回归全绿与向后兼容**：任何改动提交前必须保证 `pytest -v`（当前 `90/90`）全部通过；保持 `BrotatoBotConfig` 默认参数向后兼容；无必要不引入新的第三方依赖。
3. **严格遵守 `manager.py` 锁层次**：`self._control_lock` 保护控制状态与代次，`self._lock` 保护浏览器生命周期。**绝不可在持有 `self._control_lock` 时获取 `self._lock`**，反之亦然，避免异步死锁。
4. **关键控制路径禁静默吞错**：Reset / E-STOP / Neutralize / Reconnect / Pause / Resume 等关键路径不得使用 `except Exception: pass`，必须统一经 `_record_error()` 记录日志、错误计数与 `last_error`。
5. **性能 Baseline 必须在正常桌面会话采集**：禁止将 SSH Session 0 或无头虚拟会话下的帧率结果当作端到端实时性能结论。
6. **PowerShell 5.1 与本地代理绕过**：Windows PowerShell 5.1 不支持 `&&` / `||`（用 `;` 分隔并检查 `$LASTEXITCODE`）；脚本请求 `http://127.0.0.1:8080` 时请绕过系统代理（如 `urllib.request.ProxyHandler({})`）。
7. **实机调试会话隔离**：启动 `scripts/run_local_windows.py` 调试 Xbox Remote Play 时，持久化浏览器档案保存在用户目录 `~/.xbox-ai-player/browser-profile`，与仓库代码完全隔离。

---

## 4. 核心代码地图与 Phase 1 / 1.1 可靠性契约

### 4.1 核心文件地图
| 路径 | 职责 |
| :--- | :--- |
| `src/xbox_ai_player/bots/brotato_bot.py` | 战斗势场 + Continuous-CPA 避障、分屏列检测、UI 状态机、商店/升级/宝箱交互、`on_session_reset()` |
| `src/xbox_ai_player/bots/brotato_ocr.py` | 离线双语 `RapidOCR`（`use_cls=False`、`16×9` 帧差缓存、纯色跳过）、画面分类、属性面板解析、`BrotatoBuildBrain` |
| `src/xbox_ai_player/bots/base.py` | `LocalBotPolicy` 基类、`BotTelemetry`、`on_session_reset()` 会话重置接口 |
| `src/xbox_ai_player/capture/browser_capture.py` | `BrowserStreamSession`（原子启动、`BaseException` 取消安全 `_close_handles`）、`BrowserFrameCapturer` |
| `src/xbox_ai_player/controller/inject_gamepad.js` | W3C 虚拟手柄注入 + 独立控制心跳 `lastControlHeartbeatMs` + JS Watchdog（`50 ms` 定时 + `getGamepads()` 双检） |
| `src/xbox_ai_player/controller/web_gamepad.py` | `build_init_script()`、`WebGamepadBackend`（含 `heartbeat()`） |
| `src/xbox_ai_player/controller/safety.py` | Python 端 `SafetyGuard`（GUIDE 键屏蔽、`1.6s` Watchdog、E-STOP、Pause） |
| `src/xbox_ai_player/controller/scheduler.py` | `60 Hz` 抢占调度器 + `decision_timeout_s` 决策过期自动丢弃与回中 |
| `src/xbox_ai_player/web/manager.py` | `NasServiceManager`：控制代次、Fail-Closed E-STOP、取消感知连接、增量防溢出退避、`submit_decision()`、`_bot_loop()` |
| `src/xbox_ai_player/web/server.py` | FastAPI 接口（`409` 急停锁存、`503` 浏览器/回中失败） |
| `src/xbox_ai_player/web/index.html` | Web 控制台（`STOPPED`/`PAUSED`/`E-STOP`/`RUNNING` 徽标、独立 Reset E-STOP、Open/Reconnect 分离按钮、错误提示栏） |
| `scripts/run_local_windows.py` | 跨平台本地 PC v5.0 启动入口（Windows 默认 `msedge`，Linux/macOS 默认 `chromium`） |
| `scripts/verify_v5_real_frames.py` | 离线实机截图回归与战斗延迟基准测试（支持可选 `--scratch-dir`） |
| `tests/test_phase1_reliability.py` | Phase 1 & 1.1 全部 17 条可靠性回归测试 |
| `tests/test_brotato_and_web.py` | Brotato 算法、OCR、Web API 核心 61 条单元测试 |

### 4.2 已落地的可靠性契约与 `/api/status` 字段
- **Latched E-STOP + Fail-Closed 解锁**：触发 `POST /api/estop` 后，`manual_tap` / `start_bot` / `resume` 均返回 `HTTP 409`；`POST /api/estop/reset` 必须先确认手柄回中成功（或清理已断开会话）才解锁，回中失败时保持 `estop=true` 并返回 `HTTP 503`。
- **Control & Session Generation**：每次 `STOP`、`E-STOP`、`Reset E-STOP`、强制重连或会话清理均递增 `_control_generation`，`_bot_loop()` 与 `manual_tap()` / `start_bot()` 在 `_control_lock` 内二次校验代次，过期请求与决策直接丢弃（`stale_decision_drops`）。
- **双重 Watchdog + 决策过期保护**：浏览器端 `inject_gamepad.js` 独立维护 `lastControlHeartbeatMs`（`navigator.getGamepads()` 轮询绝不刷新心跳）；Python 调度器通过 `decision_timeout_s` 防止过期 AI 决策继续保活。
- **浏览器取消清理与防溢出退避**：`BrowserStreamSession.start()` 捕获 `BaseException` 清理局部句柄；`ensure_browser()` 采用带上限增量退避 `_retry_delay_s = min(max, max(base, delay * 2))`；重连后触发 `on_session_reset()` 清空 `prev_frame` 与瞬态/OCR 缓存。
- **`GET /api/status` 关键新增字段**：`control_state`、`neutralization_confirmed`、`control_generation`、`session_generation`、`stale_decision_drops`、`error_count`、`last_error`、`browser_reconnect_count`、`browser_retry_after_s`。

---

## 5. 后续分阶段开发路线图（严格按评审顺序）

> **前置说明**：启动 Phase 2 前，请先确认 Phase 1.1（`6215844`）复验结论；若评审有细项修改，优先闭环并回归后再推进下一阶段。

### Phase 2.0 — 端到端性能监控与 Baseline 采集（**必须先于 OCR 异步化**）
> 原则：先在未做异步化前采集一份正常桌面会话的客观 Baseline，再做优化以量化收益。
- 分段耗时埋点：`Capture Latency` / `Capture FPS`、`Combat Vision Latency`、`Local Decision Latency`、`Controller Dispatch Latency`、`OCR Inference Time`、`Scheduler Jitter`、`Frame Drop Rate`、`Stale Frame Count`、`Browser Reconnect Count`、`CPU / GPU / Memory Usage`。
- 统计聚合：`Average / P50 / P95 / P99`。
- Web Console 展示关键指标，并新增 **CSV / JSON 日志导出接口与按钮**。

### Phase 2.1 — OCR 与重图像计算异步化
- 将 `RapidOCR`（`brotato_bot.py` / `brotato_ocr.py`）与重图像处理移至独立 Worker Thread（`ThreadPoolExecutor` / `asyncio.to_thread`），避免阻塞 `asyncio` 主事件循环与 `60 Hz` 调度器。
- 并发控制：**`max_in_flight = 1` + Latest Frame Only**，丢弃积压中间帧。
- OCR 结果绑定 `frame_id`、`timestamp`、`ttl` 以及 `control_generation` + `session_generation`，过期或跨会话结果直接丢弃；保留静态画面缓存。
- 目标分频解耦：Capture `25–30 Hz` / Combat Vision `20–25 Hz` / Menu OCR `2–5 Hz`（按需触发）/ Controller Scheduler `60 Hz` / Web Telemetry `2–5 Hz`。

### Phase 2.2 — 视频冻结检测与三层独立 Watchdog
- 浏览器端使用 `requestVideoFrameCallback()` 或呈现帧计数 + `frame_id` / `capture_timestamp`，区分“游戏静态菜单画面”与“WebRTC 流真冻结”。
- 新增流状态枚举并在 Web Console 实时展示：`CONNECTED` / `STREAMING` / `STREAM_STALLED` / `RECONNECTING` / `DISCONNECTED`。
- 建立 **三层独立 Watchdog**（禁止用调度器无条件心跳掩盖上层故障）：
  1. `Layer 1 — Stream Watchdog`（视频是否持续产新帧？）
  2. `Layer 2 — Decision Watchdog`（AI 是否持续产生未过期有效决策？）
  3. `Layer 3 — Controller Watchdog`（Python ↔ 浏览器通信与 JS Watchdog 是否健康？）

### Phase 2.3 — 前后性能对比与长稳验证
- 在正常桌面会话对比优化前后 KPI，目标参考：
  - Capture FPS `≥ 25 FPS`、Capture `< 20 ms`、Combat Vision `< 30 ms`、Local Decision `< 10 ms`、Controller Dispatch `< 10 ms`、Local E2E `< 100 ms`、Scheduler 接近 `60 Hz`、连续稳定运行 `≥ 8 小时`。

### Phase 3 — Bot 智能化、模块化重构与录像回放集
1. **闭环反馈机制**：`Observe → Understand → Plan → Act → Verify → Correct`（动作结果校验、卡住恢复、重复无效动作保护、低置信度保守策略、败局状态重置）。
2. **渐进模块化拆分 `brotato_bot.py`**：逐步拆分为 `bots/brotato/{config,perception,tracking,combat_policy,menu_policy,shop_strategy,build_strategy,state_machine,recovery,telemetry,bot}.py`，每步保持既有回归测试全绿。
3. **真实游戏录像回放回归测试集**：覆盖 Solo、2P/3P/4P、高密怪潮、角色遮挡、商店与刷新、选人/选武器/选难度、结算/重开、断流冻结、多分辨率与中英文界面。

---

## 6. 每阶段交付清单与常用命令速查

### 每阶段交付标准（6 项）
1. Git Commit ID（`main` 分支已推送）。
2. 修改文件清单及主要变更说明。
3. 新增测试用例及完整 `pytest -v` 回归结果。
4. 性能优化前后对比数据（正常桌面会话实测）。
5. 已知问题及尚未解决的风险。
6. 更新后的部署与使用文档（`README.md` / `docs/LOCAL_PC_SETUP.md`）。

### 常用开发命令（Windows PowerShell 5.1）
```powershell
# 严格语法检查与全量回归（当前基线 90 passed）
.\.venv\Scripts\python.exe -W error::SyntaxWarning -m py_compile src\xbox_ai_player\capture\browser_capture.py src\xbox_ai_player\controller\scheduler.py src\xbox_ai_player\web\manager.py src\xbox_ai_player\web\server.py
.\.venv\Scripts\pytest.exe -v

# 离线实机帧基准回归
.\.venv\Scripts\python.exe scripts\verify_v5_real_frames.py

# 启动本地 PC Web 控制台 + 原生 Edge 串流（默认安全暂停）
.\.venv\Scripts\python.exe scripts\run_local_windows.py
```
