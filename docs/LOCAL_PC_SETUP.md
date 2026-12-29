# 本地 PC 部署与继续开发指南（v5.0 · 零 NAS / 零 Docker / 零云端大模型）

本文档说明如何在任意 **Windows 11/10 / Linux / macOS** 电脑上直接克隆仓库、一键安装依赖并运行 **Xbox AI Player v5.0**（完全脱离黑群晖 NAS、Docker 与云端大模型）。

---

## 1. v5.0 架构与实测表现

相比运行在 Celeron J1900 NAS 上的 v4.x（`192×108`、`~8–13 Hz`、纯 RGB 阈值），v5.0 在普通笔记本 / 台式机上直接运行：

- **原生浏览器 WebRTC 串流**：Windows 默认复用系统 **Microsoft Edge**（支持硬件解码），Linux/macOS 使用 Playwright **Chromium**，注入 W3C Standard Gamepad API。
- **高分辨率战斗势场**：`384×216` @ `25 Hz` OpenCV 加速连续 CPA 走位与躲弹幕（Intel Core Ultra 7 实测单帧中位耗时 **~6.65 ms**，理论上限 **~150 Hz**）。
- **离线双语语义决策（中 + 英）**：内置 `RapidOCR`（`onnxruntime`，默认 `use_cls=False`、`intra_op_num_threads=4`、`16×9` 帧差缓存 + 纯色帧跳过），配合移植自 `SZMods-PotatoBot/build.gd` 的 `BrotatoBuildBrain`（读取真实属性面板、动态赤字权重、远程武器白名单、陷阱道具硬拦截）。
- **全流程单人 & 2P/3P/4P 合作支持**：自动覆盖选人 / 选武器 / 选难度 / 波间升级 / 商店购买与刷新 / 结算与异常识别，同时提供 `http://127.0.0.1:8080` Web 控制台实时雷达监控与调参。

---

## 2. 新设备同步与一键安装

### Windows 11 / 10（推荐复用系统 Edge）

前提：已安装 Python 3.10–3.12（勾选 `Add Python to PATH`）和 Git。

```powershell
# 1. 克隆仓库
git clone https://github.com/alexgang/xbox-ai-player.git
cd xbox-ai-player

# 2. 一键创建 .venv 并安装 v5.0 完整依赖（含 OpenCV + RapidOCR + pytest）
.\scripts\setup_windows.ps1

# 3. 启动本地 Web 控制台 + 原生 Edge 串流（默认安全暂停状态启动）
.\.venv\Scripts\python.exe scripts\run_local_windows.py
```

如果不运行 PowerShell 脚本，也可手动安装：

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[local,dev]"
.\.venv\Scripts\python.exe scripts\run_local_windows.py
```

### Linux / macOS（使用 Playwright Chromium）

```bash
git clone https://github.com/alexgang/xbox-ai-player.git
cd xbox-ai-player

python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -e ".[local,dev]"
playwright install chromium

python scripts/run_local_windows.py --browser chromium
```

> 说明：`pyproject.toml` 将 `opencv-python-headless` 和 `rapidocr-onnxruntime` 放在可选依赖组 `.[local]` 中，确保黑群晖 J1900 的 Docker 镜像（`pip install .`）继续保持精简，而任意 PC 执行 `pip install -e ".[local,dev]"` 即可一次性装齐全部本地视觉与测试依赖。

---

## 3. 常用启动参数与网络代理

`scripts/run_local_windows.py` 常用参数：

| 参数 | 默认值 | 说明 |
| :--- | :--- | :--- |
| `--mode` | `solo` | 运行模式：`solo` / `coop2` / `coop3` / `coop4` |
| `--player-color` | 自动 | 手动覆盖玩家光圈颜色（单人默认 `solo`，合作默认 `orange`） |
| `--browser` | Win: `msedge` / 其他: `chromium` | 浏览器内核：`msedge` / `chrome` / `chromium` |
| `--loop-hz` | `25.0` | Bot 主循环频率（最高 `60.0`），会同步成为 Web 控制台启动时的默认频率 |
| `--analysis-width` / `--analysis-height` | `384` / `216` | 战斗视觉分析分辨率 |
| `--auto-run` | 关闭 | 启用后启动即自动开启 `auto_shop` 与 `auto_start_run`（默认暂停，便于先确认登录与画面） |
| `--port` / `--host` | `8080` / `127.0.0.1` | FastAPI Web 控制台监听地址与端口 |
| `--proxy` | 自动探测 | 指定浏览器代理 URL（如 `http://127.0.0.1:7890`） |
| `--no-proxy` | 关闭 | 禁用代理与自动探测，强制直连 |
| `--no-auto-browser` | 关闭 | 启动 FastAPI 后不自动拉起浏览器（可在控制台手动点击打开） |

### 关于 Xbox Remote Play 地区出口代理

代理按以下优先级生效：
1. `--no-proxy`（强制直连）
2. `--proxy <url>`
3. 环境变量 `XBOX_BROWSER_PROXY`（可在 `.env` 中参考 `.env.example` 配置）
4. 若上述均未设置，启动脚本会快速探测局域网默认代理 `192.168.2.1:7890`（`0.3s` 超时），不可达则自动回退 `DIRECT` 直连，不会阻塞启动。

示例：

```powershell
# 双人合作（2P 橙圈）+ 指定本地代理 + 自定义端口
.\.venv\Scripts\python.exe scripts\run_local_windows.py --mode coop2 --player-color orange --proxy http://127.0.0.1:7890 --port 8088

# 直连 + 启动后立即自动开始
.\.venv\Scripts\python.exe scripts\run_local_windows.py --no-proxy --auto-run
```

---

## 4. 首次登录与 Web 控制台操作

1. **登录态持久化**：浏览器用户数据保存在 `~/.xbox-ai-player/browser-profile`（与仓库代码分离，不会随 `git` 提交）。首次在新设备启动后，在弹出的 Edge / Chromium 窗口登录微软账号并连接 Xbox 主机即可，后续启动无需重复登录。
2. **控制台地址**：打开 `http://127.0.0.1:8080`，支持：
   - 实时查看雷达叠加画面与状态遥测（`phase` / `process_ms` / `threat_count` / `menu_screen` / `cards_summary`）；
   - 切换 Solo 与 2P/3P/4P 合作槽位、颜色与自动开局开关；
   - 在线调整权重参数、手动点按 `A/B/X/Y` 或方向键、一键暂停 / 恢复 / 急停（E-STOP）。
3. **默认安全保护与 Phase 1 / 1.1 可靠性增强**：
   - 不传 `--auto-run` 时，服务启动后默认处于 `paused=True` 状态，方便先确认串流画面与手柄连接正常，再在控制台点击「▶ 启动 Bot」或「继续」。
   - **锁存急停（Latched E-STOP）与 Fail-Closed 解锁**：状态机明确区分 `STOPPED` / `PAUSED` / `E-STOP` / `RUNNING`。触发 `POST /api/estop` 后，普通 `manual_tap`、`/api/resume`、`/api/start` 均返回 `409 Conflict` 且绝不会自动解除急停；引入 **Control Generation（控制代次）** 使跨 STOP/E-STOP/Reset/重连边界的旧请求与过期决策全部失效；调用 `POST /api/estop/reset` 时若手柄回中失败，保持急停锁存并返回 `HTTP 503`（`neutralization_confirmed=false`）。
   - **浏览器异常恢复与取消安全清理**：浏览器启动失败、任务取消（`asyncio.CancelledError`）或页面意外关闭时，`browser_connected` 安全返回 `False`、释放底层资源并记录 `last_error` 与 `error_count`；控制台区分「🔌 打开浏览器」（`POST /api/browser/open`）与「🔄 强制重连浏览器」（`POST /api/browser/reconnect`，先回中并清空旧帧/追踪/OCR 缓存），自动重连采用带上限的增量防溢出指数退避。
   - **双重 Watchdog + 决策过期保护**：保留 Python `SafetyGuard`（`watchdog_timeout_s=1.6`），调度器支持 `decision_timeout_s` 避免过期 AI 决策继续保活，同时在浏览器注入端 `inject_gamepad.js` 维护独立 JS Watchdog（`browser_watchdog_timeout_ms=800`，`navigator.getGamepads()` 轮询不刷新控制心跳），超时自动释放全部按键并回中摇杆。
   - **Phase 2.0A 可靠性收尾**：① 回中需回读确认浏览器端虚拟手柄对象存在、`connected=true`、所有轴回中、所有按键释放（区分 Command Sent / Command Executed / Controller State Verified，Python 侧独立校验），无法确认时保持急停且 `POST /api/estop/reset` 返回 `HTTP 503` 并在控制台显示原因；**该确认仅代表浏览器端状态已确认，不等于 Xbox 主机已确认收到输入**。② 急停/普通 STOP 的代次失效在等待任何锁或普通控制 I/O 之前同步完成，并取消在途控制任务；回中有超时限制。③ 浏览器清理失败（scheduler/session 关闭失败）时保持急停并保留恢复错误，不会误清 `last_error`；旧会话失效与回中均无法确认时绝不解除锁存。④ 暂停状态下手动按键只临时解除执行门，不会覆盖并发触发的 Resume；Pause/Resume/Start 均推进控制代次（暂停前决策在恢复后作废），重叠 Pause/Resume 点击收敛到最新意图。⑤ 调度器 Active Step 与 Pending Plan 各自维护决策有效期，新计划不延长旧动作，基于观测时间过期的决策直接丢弃，正常完成的动作清理截止时间且不再计入 `expired_plan_count`；写入/兜底回中连续失败时清空失效队列并记录故障，连续失败达阈值后后台任务安全退出（`running` 同步、不重放旧计划，可安全重启）。⑥ `SafetyGuard` 仅在底层成功后更新已应用状态，通信异常/超时标记 UNKNOWN 并保持急停，回中做有限退避重试；底层写入串行化并带超时，迟到的旧写入会在急停锁存后被二次回中，无法覆盖回中。
   - **Phase 2.0B 性能监控基础设施**：控制台新增「📊 性能监控（Phase 2.0B）」卡片，展示 Pipeline Timeline（T0–T5）聚合指标（Average/P50/P95/P99）与 KPI 对比，并提供 **⬇ 导出 JSON / ⬇ 导出 CSV / ⬇ 导出指标 CSV** 按钮（`GET /api/metrics/export/json`、`GET /api/metrics/export/csv`、`GET /api/metrics/export/summary.csv`）；完整数据接口 `GET /api/metrics`、最近时间线 `GET /api/metrics/timeline?limit=N`。详见下方「4.1 性能监控与 Baseline 采集」。

### 4.1 性能监控与 Baseline 采集（Phase 2.0B）

- **指标口径**：埋点覆盖 `capture_latency_ms`、`capture_fps`、`combat_vision_latency_ms`、`decision_latency_ms`、`controller_dispatch_latency_ms`、`browser_apply_latency_ms`、`scheduler_jitter_ms`、`scheduler_wait_ms`、`scheduler_tick_hz`、`bot_loop_hz`、`event_loop_lag_ms`、`frame_age_ms`、`ocr_inference_ms`、`local_pipeline_latency_ms`、`estop_latch_latency_ms`、`estop_neutralize_latency_ms`（均提供 Average / P50 / P95 / P99），以及 `stale_frame_count`、`browser_reconnect_count`、`stale_action_executed`、`incorrect_expiration_count`、`frame_drop_rate`、`ocr_cache_false_hit_count`、`ocr_cache_false_hit_heuristic_count`、`neutralize_failure_count`、`scheduler_exit_count`、`watchdog_trigger_count`（Python 侧兼容别名）、`watchdog_python_trigger_count`、`watchdog_js_trigger_count`（未采集为 `null` 未知）、CPU / 内存 / GPU 占用。每次成功写入的 `controller_dispatch_latency_ms` / `browser_apply_latency_ms` 只经统一入口采样一次；`estop_latch_latency_ms` 保留样本量 n（metrics `count`、status `estop_latch_latency_sample_count`、KPI `sample_size`）。
- **Pipeline Timeline T0–T5**：T0 **Python 发起采集请求（`BrowserFrameCapturer.capture()` 在 `page.evaluate` 之前取时间戳，不是视频帧就绪）** → T1 Capture Complete（含浏览器往返与本地 JPEG 提取）→ T2 Vision Complete → T3 Decision Ready → T4 Action Scheduled → T5 Gamepad Applied（浏览器应用完成）；每条动作记录带 `frame_id / decision_id / control_generation / session_generation / capture_ms / vision_ms / ocr_ms / decision_ms / scheduler_wait_ms / browser_apply_ms / controller_dispatch_ms / observation_age_ms / frame_age_ms / action_applied / clock_source`，被拒绝或写入失败的决策也会记录 `action_applied=false` 与 `drop_reason`（含 `deadline_passed_after_lock` / `deadline_passed_during_write` / `gated_during_dispatch`）；`clock_sources` 字段说明 T0–T5 使用单调时钟 `time.perf_counter()`，墙钟时间仅用于 `recorded_at_ts` / `generated_at`。
- **注意**：`Local Pipeline Latency` 只计算本地发起采集请求（T0）到浏览器虚拟手柄应用（T5）的耗时，**不含 Xbox 主机渲染、WebRTC 编解码与网络回传**；“回中确认”仅确认浏览器端虚拟手柄状态，不代表 Xbox 主机已确认应用输入。GPU 指标优先通过可选 `pynvml` 采集，不可用时在 `gpu_note` 中如实标注降级，不引入新依赖。`ocr_cache_false_hit_count` / `ocr_cache_false_hit_heuristic_count` 是**启发式估算**：粗粒度 16×9 缓存命中但 32×18 细粒度签名显示帧已变化（会被强制重新 OCR），不是 OCR 真值错误率。Watchdog 触发计数分列：`watchdog_python_trigger_count` 为 Python SafetyGuard 侧（`watchdog_trigger_count` 为兼容别名），`watchdog_js_trigger_count` 为浏览器 JS 侧，未采集时为 `null`（未知，非 0）。**重连语义**：`/api/browser/reconnect` 仅重建控制会话（`browser_connected` / `session_generation` / `browser_reconnect_count`），不保证 Xbox 视频流恢复（通常回到主机列表页、需人工点击主机卡片重新进入串流）；报告需分开报告“控制会话重建”与“视频实际恢复”两个结果。
- **KPI 对比**（`GET /api/metrics` 的 `kpis` 字段给出当前 `observed/status`，并附 `sample_size`）：Combat Capture FPS ≥ 25（P50）、Bot Loop ≥ 25 Hz（P50）、Scheduler Tick ≥ 60 Hz（P50）、Combat Vision P95 ≤ 30 ms、Decision P95 ≤ 10 ms、Controller Dispatch P95 ≤ 15 ms、Local Pipeline P95 ≤ 100 ms、Scheduler Jitter P95 ≤ 10 ms、E-STOP 逻辑锁存 P95 ≤ 50 ms、正常通信下回中确认 P95 ≤ 150 ms、Stale Action Executed = 0、Incorrect Expiration Count = 0。
- **导出接口用法**：控制台按钮直接下载；脚本访问 `http://127.0.0.1:8080` 时需绕过系统代理（红线 6），例如：
  ```python
  import urllib.request
  opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
  with opener.open("http://127.0.0.1:8080/api/metrics/export/json") as r:
      data = r.read()
  ```
  或在 PowerShell 使用 `curl.exe --noproxy "*" http://127.0.0.1:8080/api/metrics/export/csv -o timeline.csv`；汇总 P50/P95/P99 CSV 位于 `GET /api/metrics/export/summary.csv`（控制台「⬇ 导出指标 CSV」按钮）。导出内容只在 HTTP 响应/本地文件中，不写入仓库跟踪文件。
- **2026-12-29 实机 Baseline 解读**：历史实测报告中的 T0 表述按“Python 发起采集请求时间”口径理解（不改历史数据）；Watchdog 需分列 Python/JS 侧（JS 未采集标未知）；OCR 缓存误命中为启发式估算；急停锁存延迟需带样本量 n；重连需分开报告控制会话重建与视频实际恢复。异常关闭页面/浏览器时出现的回中失败与调度器退出属于安全退出保护（队列清空、不再驱动手柄、可安全重启且不重放旧动作），最终回到 `PAUSED/STOPPED` 且 `neutralization_confirmed=true`。
- **真实 Baseline 采集场景（待用户在正常桌面会话登录 Xbox Remote Play 后执行）**：
  1. 浏览器连接 Bot 停止
  2. Solo 战斗 OCR OFF
  3. Solo 战斗 OCR ON
  4. 商店与升级界面
  5. 2P 合作战斗
  6. 断流 / 重连 / 急停
  前提：必须在**正常桌面会话**采集（红线 5，不可用 SSH Session 0 / 无头虚拟会话）；需要用户本人在浏览器中登录 Xbox Remote Play 并连接主机；每个场景稳定运行约 30–60 秒后点击导出 JSON/CSV 并记录场景名；本轮未做实机串流，真实 Baseline 数值尚未采集。

---

## 5. 代码地图与继续开发

| 路径 | 职责 |
| :--- | :--- |
| `src/xbox_ai_player/bots/brotato_bot.py` | 势场走位、Continuous-CPA 预测、合作分屏列检测、UI 状态机与商店交互核心 |
| `src/xbox_ai_player/bots/brotato_ocr.py` | 离线双语 `RapidOCR` 封装、画面语义分类、属性面板解析与 `BrotatoBuildBrain` 构筑大脑 |
| `src/xbox_ai_player/capture/browser_capture.py` | Playwright 持久化浏览器会话、代理配置与帧采集 |
| `src/xbox_ai_player/metrics.py` | Phase 2.0B 性能监控：Pipeline Timeline（T0–T5）、Average/P50/P95/P99 聚合、KPI 评估、CSV/JSON 导出与系统资源采样 |
| `src/xbox_ai_player/web/manager.py` | 后台 Bot 主循环（`default_loop_hz`）、性能埋点、参数热更新、自定义脚本热加载与状态遥测 |
| `src/xbox_ai_player/web/server.py` | FastAPI 控制台 API（`/api/status`、`/api/metrics`、`/api/metrics/timeline`、`/api/metrics/export/json`、`/api/metrics/export/csv`、`/api/metrics/export/summary.csv`、`/api/start`、`/api/stop`、`/api/estop`、`/api/estop/reset`、`/api/browser/open`、`/api/browser/reconnect`、`/api/bot/params`、`/api/frame.jpg` 等） |
| `src/xbox_ai_player/web/index.html` | 移动端/桌面端自适应 Web 控制台页面（含性能监控卡片与 CSV/JSON 导出按钮） |
| `tests/test_phase2_metrics.py` | Phase 2.0B 性能监控与导出接口回归测试 |
| `tests/test_phase2_reliability.py` | Phase 2.0A 可靠性专项回归测试 |
| `tests/test_phase2_0_audit_gaps.py` | 2026-12-29 评审清单缺口回归测试（21 条） |
| `tests/test_phase2_reviewer_followup.py` | reviewer 第二组修复回归测试（锁内期限复核/三态/单次采样/T0 与 Watchdog/OCR 启发式/急停锁存 12 条） |
| `scripts/run_local_windows.py` | 跨平台本地 PC v5.0 启动入口（无 NAS / 无 Docker） |
| `scripts/verify_v5_real_frames.py` | 实机截图离线回归与战斗延迟基准测试脚本（支持 `--scratch-dir`） |
| `tests/test_brotato_and_web.py` | 核心 Bot、OCR 决策与 Web API 单元测试套件 |

### 运行单元测试与离线回归

```powershell
# 运行全量单元测试（含 Phase 1 可靠性回归测试）
# 说明：Playwright E2E 测试（test_browser_gamepad_e2e.py / test_phase1_reliability.py）需提前执行一次 .\.venv\Scripts\playwright.exe install chromium
.\.venv\Scripts\pytest.exe -v

# 语法与警告检查
.\.venv\Scripts\python.exe -W error::SyntaxWarning -m py_compile scripts\run_local_windows.py scripts\verify_v5_real_frames.py src\xbox_ai_player\bots\brotato_bot.py src\xbox_ai_player\bots\brotato_ocr.py src\xbox_ai_player\web\manager.py src\xbox_ai_player\web\server.py

# 离线实机帧验证（可选传入 --scratch-dir 指向本地额外截图目录；缺少样本会自动跳过）
.\.venv\Scripts\python.exe scripts\verify_v5_real_frames.py
.\.venv\Scripts\python.exe scripts\verify_v5_real_frames.py --scratch-dir path\to\extra_screenshots
```

### 同步更新到其他设备

在另一台已克隆的设备上：

```bash
git pull origin main
pip install -e ".[local,dev]"
```

> 仓库 `.gitignore` 已自动忽略 `.venv/`、`.worktrees/`、`logs/`、`data/`、`scripts/_xbox*.py`、`docs/tasks/` 等本地运行产物与调试脚本，避免误提交敏感信息或大文件。

---

## 6. 相关文档

- 跨机器接手开发与 Phase 2/3 路线图：[AGENT_HANDOFF.md](AGENT_HANDOFF.md)
- 项目架构评审与后续演进方向（YOLO / 图标 pHash / 采集卡对比）：[AUSTRA_REVIEW_SUMMARY.md](AUSTRA_REVIEW_SUMMARY.md)
- 黑群晖 NAS（J1900 Docker）历史部署方案：[NAS_SYNOLOGY_J1900.md](NAS_SYNOLOGY_J1900.md)
