# Xbox AI Player — 跨机器开发与调试交接指南（Phase 1.1 → Phase 2 / 3）

本文档面向在**新 PC 设备**上接手开发与调试的工程师 / AI Coding Agent，提供零本机耦合的一键环境拉起、当前基线说明、架构与可靠性契约，以及后续 **Phase 2.0 → 2.1 → 2.2 → 2.3 → Phase 3** 的分阶段开发路线图。

---

## 1. 项目现状与当前基线

- **公开仓库**：`https://github.com/alexgang/xbox-ai-player.git`（分支 `main`）
- **当前基线**：**Phase 2.0（2.0A 可靠性收尾 + 2.0B 性能监控，含 2026-12-29 reviewer 8 项清单缺口修复 + reviewer 第二组修复）**，自动化回归测试 **`145/145` 全绿**，无新增第三方依赖。

| Commit | 阶段 | 核心内容 | 测试基线 |
| :--- | :--- | :--- | :--- |
| `d3f4ca6` | **v5.0 Native PC** | 脱离 NAS/Docker，本地 PC `384×216` @ `25 Hz` OpenCV + 离线双语 `RapidOCR` + `SZMods-PotatoBot/build.gd` 构筑大脑 + 2P/3P/4P 合作 | `61/61` |
| `4749c02` | **公开仓同步** | 仓库公开，文档统一为 HTTPS 克隆 | 同上 |
| `679bede` | **Phase 1** | Latched E-STOP 锁存、Browser Session 原子初始化与异常恢复、浏览器端独立 JS Watchdog（`browser_watchdog_timeout_ms=800`） | `80/80`（含真实 Chromium E2E） |
| `6215844` | **Phase 1.1** | Control Generation 控制代次、Fail-Closed E-STOP 解锁（HTTP 503）、`BaseException` 取消安全清理、增量防溢出退避、UI 拆分 Open/Reconnect、重连清旧帧与会话缓存、决策过期保护 | `90/90`（含全部可靠性专项回归） |
| `422793f` | **Phase 2.0** | Phase 2.0A 可靠性收尾（回中确认、急停与 I/O 解耦、清理失败保持锁存、Pause/Resume 竞态、独立 deadline、过期计数）+ Phase 2.0B 性能监控与 CSV/JSON 导出 | `112/112` |
| `25af2cf` | **Phase 2.0 清单审计补齐** | SafetyGuard UNKNOWN/有限退避/串行超时 I/O、调度器连续失败安全退出与重启、WebGamepad 连接校验、STOP 代次同步失效、Pause/Resume/Start 代次与重叠点击、2.0B 新增指标与 KPI、21 条缺口回归测试 | `133/133` |
| 本轮（reviewer 第二组） | **锁与期限竞态 + 指标口径修复** | SafetyGuard 锁内 deadline 复核与 APPLIED/SKIPPED/NEUTRALIZED 三态、迟到确认不计成功、派发延迟单入口采样、T0 口径修正、Watchdog Python/JS 分列（JS 未知为 null）、OCR 缓存误命中启发式标注、急停锁存样本量 n 与 OCR 忙时回归、重连/安全状态文档口径 | **`145/145`** |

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
2. **保持回归全绿与向后兼容**：任何改动提交前必须保证 `pytest -v`（当前 `145/145`）全部通过；保持 `BrotatoBotConfig` 默认参数向后兼容；无必要不引入新的第三方依赖。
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
| `src/xbox_ai_player/metrics.py` | Phase 2.0B `PerformanceMonitor`（Timeline T0–T5、Average/P50/P95/P99 聚合、KPI 评估、CSV/JSON 导出）、`PipelineContext`/`PipelineTimelineRecord`、`SystemMetricsSampler`（标准库 CPU/内存 + GPU 降级） |
| `tests/test_phase2_metrics.py` | Phase 2.0B 性能监控回归（聚合、Timeline、导出接口、控制台、E-STOP 延迟指标、Bot 主循环埋点等 14 条） |
| `tests/test_phase2_reliability.py` | Phase 2.0A 可靠性专项回归（回中验证、急停不等 I/O、清理失败、暂停竞态、独立 deadline、过期计数等 8 条） |
| `tests/test_phase2_0_audit_gaps.py` | 2026-12-29 清单缺口回归（SafetyGuard UNKNOWN/重试/串行超时、调度器连续失败/重启、断连手柄 503、阻塞写入 STOP、暂停/启动代次与重叠点击、2.0B 新指标与 OCR 缓存误命中等 21 条） |
| `tests/test_phase2_reviewer_followup.py` | reviewer 第二组修复回归（锁内 deadline 复核三场景、三态结果、派发延迟单次采样、T0/Watchdog/OCR 启发式/急停 n 口径、OCR 忙时急停锁存 12 条） |

### 4.2 已落地的可靠性契约与 `/api/status` 字段
- **Latched E-STOP + Fail-Closed 解锁**：触发 `POST /api/estop` 后，`manual_tap` / `start_bot` / `resume` 均返回 `HTTP 409`；`POST /api/estop/reset` 必须先确认手柄回中成功（或清理已断开会话）才解锁，回中失败时保持 `estop=true` 并返回 `HTTP 503`。
- **Control & Session Generation**：每次 `STOP`、`E-STOP`、`Reset E-STOP`、`Pause`、`Resume`、`Start`、强制重连或会话清理均递增 `_control_generation`；`STOP` / `E-STOP` / 重连的代次失效在等待任何锁或普通控制 I/O 之前同步完成，并取消在途控制任务；`_bot_loop()` 与 `manual_tap()` / `start_bot()` 在 `_control_lock` 内二次校验代次，过期请求与决策直接丢弃（`stale_decision_drops`）。暂停前产生的决策在 Resume 后因代次变化自动作废；重叠 Pause/Resume 点击通过 `_pause_intent_version` 串行收敛到最新用户意图。
- **双重 Watchdog + 决策过期保护**：浏览器端 `inject_gamepad.js` 独立维护 `lastControlHeartbeatMs`（`navigator.getGamepads()` 轮询绝不刷新心跳）；Python 调度器通过 `decision_timeout_s` 防止过期 AI 决策继续保活。
- **浏览器取消清理与防溢出退避**：`BrowserStreamSession.start()` 捕获 `BaseException` 清理局部句柄；`ensure_browser()` 采用带上限增量退避 `_retry_delay_s = min(max, max(base, delay * 2))`；重连后触发 `on_session_reset()` 清空 `prev_frame` 与瞬态/OCR 缓存。
- **`GET /api/status` 关键新增字段**：`control_state`、`neutralization_confirmed`、`control_generation`、`session_generation`、`pause_epoch`、`stale_decision_drops`、`scheduler_running`、`scheduler_last_fault`、`safety_state_unknown`、`watchdog_trigger_count`（Python 侧兼容别名）、`watchdog_python_trigger_count`、`watchdog_js_trigger_count`（未采集时为 `null` 未知）、`watchdog_js_trigger_count_collected`、`estop_latch_latency_sample_count`、`error_count`、`last_error`、`browser_reconnect_count`、`browser_retry_after_s`。

### 4.3 Phase 2.0A 可靠性收尾契约（可靠性补丁，未改变外部 API 语义）
- **三级回中确认（Command Sent / Command Executed / Controller State Verified）**：`WebGamepadBackend.reset()` 不再把“JS 表达式未抛异常”当作成功，而是要求页面内虚拟手柄对象存在、`reset()` 确实执行、`connected === true`，并在 Python 侧独立校验回读的 `axes/buttons` 确认所有轴回中、所有按键释放；对象缺失、断连、超时或回读仍非中立都会抛错。`SafetyGuard.reset()` 只在底层确认回中后才记录 neutral 状态。
  - **注意**：这里的“已确认”仅指**浏览器端虚拟手柄状态已确认**，**不等于 Xbox 主机已确认收到或应用了输入**（主机侧确认需要主机/串流侧回执，当前项目不具备该能力）。
- **SafetyGuard 通信异常与写序**：`last_applied_state` 只在底层写入成功后才更新；通信超时/异常/取消会把状态标记为 UNKNOWN（`applied_state_unknown=true`），后续急停/暂停门控与调度器通过 `is_confirmed_neutral` 强制回中，避免“假中立”跳过复位。回中内置有限退避重试（`comm_retry_attempts=2`、`comm_retry_base_delay_s=0.05`、上限 `0.4s`），失败时保持急停锁存；所有底层写入经内部 `_io_lock` 串行化并受 `io_timeout_s` 限制；若写入在途期间急停/暂停被锁存，写入完成后立即二次回中，迟到的旧指令无法覆盖回中。
- **E-STOP / STOP 与手柄 I/O 解耦**：`stop_bot(estop=True)` 在持有任何锁或等待任何 Playwright I/O 之前同步锁存逻辑急停、递增控制代次、标记 SafetyGuard 急停；普通 `stop_bot(estop=False)` 同样先同步递增代次并取消在途控制任务/循环，再在有界超时内获取控制锁执行回中。回中超时/失败时保持锁存且 `neutralization_confirmed=false`；同时记录 `estop_latch_latency_ms`（从请求计时起点 `request_started_ts`/`/api/estop` 进入处理到同步锁存完成）与 `estop_neutralize_latency_ms`、`neutralize_failure_count`；`estop_latch_latency_ms` 保留样本量（`status.estop_latch_latency_sample_count`、`metrics.estop_latch_latency_ms.count`、`snapshot.estop_latch_latency_sample_count`、KPI `sample_size`）。浏览器端独立 JS Watchdog 仍作为最终兜底。
- **调度器连续故障与安全重启**：`PreemptiveActionScheduler` 捕获 `set_state` 与兜底 `reset` 异常，清空失效队列并记录 `last_fault` / `fault_count`；连续失败达到 `max_consecutive_failures`（默认 3）时后台任务安全退出，`_run_loop` 的 `finally` 同步 `running=false`、清空队列并计入 `scheduler_exit_count`；再次 `start()` 可正常重启且不会重放旧计划。退出后控制器不会被继续驱动，队列已清空，下一次启动前不会重放旧动作。
- **清理失败保持急停**：`_cleanup_browser_locked()` 返回结构化结果（`scheduler_stopped` / `session_closed` / `neutralized` / `error`），失败的 session / scheduler 句柄会被保留以便重试；`reset_estop()` 在清理未成功或旧会话失效/回中无法确认时保持锁存、保留 `last_error` 并返回 HTTP 503，不会清空错误。
- **Pause/Resume/Start 版本化**：`Pause` / `Resume` / `Start` 均递增 `_control_generation` 与 `_pause_epoch`；每次 Pause/Resume 点击先同步递增 `_pause_intent_version`，在 `_control_lock` 内复核最新意图后才应用，重叠点击收敛到最后一次操作；`Start` 的重叠请求按最新意图合并/幂等返回，跨 STOP/E-STOP/Reset 边界的旧请求仍被拒绝。`manual_tap()` 在暂停状态下仅临时解除执行门 `SafetyGuard.paused`，并在 `finally` 中仅当 `_pause_epoch`、控制代次与暂停意图均未变化时才恢复暂停，避免覆盖并发的 Resume。
- **调度器有效期分离与锁内复核**：Active Step 与 Pending Plan 各自维护 `decision_deadline`；新计划只替换未来动作、不延长当前动作有效期；决策截止时间基于原始观测时间（`ActionPlan.observed_at` / `submit_plan(observed_ts=...)` + ttl），观测已过期的决策在执行前直接丢弃；正常完成的动作清理自身 deadline 且不计入 `expired_plan_count`，仅丢弃尚未完成动作时计数。`SafetyGuard.set_state(state, deadline_ts=..., deadline_clock=...)` 在**拿到 `_io_lock` 之后、真正写入后端之前**再次复核 deadline（过期则返回 `SKIPPED` 且不写后端），并在后端确认返回后再复核一次（迟到确认返回 `NEUTRALIZED` 并立即回中，不计为已应用）；`set_state` 显式返回 `APPLIED / SKIPPED / NEUTRALIZED` 三态（`scheduler.last_dispatch_outcome / last_dispatch_reason` 同样记录），暂停/急停直接返回路径分别标记已跳过或已回中，绝不误记为成功应用。时间线丢弃原因区分 `deadline_passed_before_dispatch / deadline_passed_after_lock / deadline_passed_during_write / gated_during_dispatch`。

### 4.4 Phase 2.0B 端到端性能监控与 Baseline 采集基础设施
> 本阶段只做埋点、聚合、控制台展示与导出，不改 OCR 同步/异步实现（2.1 才做异步化）。不引入第三方依赖；`BrotatoBotConfig` 默认参数保持不变。

- **Pipeline Timeline（T0–T5）**：`src/xbox_ai_player/metrics.py` 定义 `PipelineContext` 与 `PipelineTimelineRecord`，`manager._bot_loop()` 在采帧/决策阶段填充 T0–T3（**`t0_ts` = Python 发起采集请求的时刻**，即 `BrowserFrameCapturer.capture()` 在 `page.evaluate` 之前记录的 `time.perf_counter()`，**不是视频帧就绪时间**；`t1_ts` = 采集完成时间戳），`PreemptiveActionScheduler._dispatch_state()` 在派发虚拟手柄时填充 T4–T5，并写入 `PerformanceMonitor`（有界 `deque`，默认保留最近 2048 条）。每条动作记录包含关联字段：
  `frame_id`、`decision_id`、`control_generation`、`session_generation`、`capture_ms`、`vision_ms`、`ocr_ms`、`decision_ms`、`scheduler_wait_ms`、`browser_apply_ms`、`controller_dispatch_ms`、`observation_age_ms`、`frame_age_ms`、`action_applied`、`clock_source`（默认 `monotonic_perf_counter`；另附 `t0_ts..t5_ts`、`recorded_at_ts`、`drop_reason`）。
  时间阶段：`T0 Python Capture Request Initiation → T1 Capture Complete → T2 Vision Complete → T3 Decision Ready → T4 Action Scheduled → T5 Gamepad Applied`；`observation_age_ms = T5 - T0`；`capture_ms = T1 - T0` 包含浏览器 `page.evaluate` 往返与本地 JPEG 提取开销；`browser_apply_ms` 为 SafetyGuard 实测的底层浏览器写入耗时；`frame_age_ms` 为动作应用/丢弃时相对 T0 的年龄。
  在控制代次门控、调度器过期或控制器写入失败时也会写入 `action_applied=false` 的记录（`drop_reason=control_gate_rejected / scheduler_rejected / deadline_passed_before_dispatch / deadline_passed_after_lock / deadline_passed_during_write / gated_during_dispatch / dispatch_failed:<Exc>`）。
  `GET /api/metrics` 额外返回 `clock_sources` 与 `metric_semantics`，明确所有 T0–T5 / 延迟计算使用高分辨率单调时钟 `time.perf_counter()`（`clock_source=monotonic_perf_counter`），`recorded_at_ts` / `generated_at` 仅用墙钟 `time.time()`，不参与延迟计算。
- **指标埋点（§5 2.0 列表 + reviewer 补充）**：
  - 时序类（Average / P50 / P95 / P99 聚合）：`capture_latency_ms`、`capture_fps`、`combat_vision_latency_ms`、`decision_latency_ms`、`controller_dispatch_latency_ms`、`browser_apply_latency_ms`、`scheduler_jitter_ms`、`scheduler_wait_ms`、`scheduler_tick_hz`、`bot_loop_hz`、`event_loop_lag_ms`、`frame_age_ms`、`ocr_inference_ms`、`local_pipeline_latency_ms`、`estop_latch_latency_ms`、`estop_neutralize_latency_ms`。
  - 计数类：`stale_frame_count`、`browser_reconnect_count`、`stale_action_executed`、`incorrect_expiration_count`、`expired_plan_count`、`frames_captured`、`frames_dropped`、`ocr_inference_count`、`ocr_cache_false_hit_count`、`ocr_cache_false_hit_heuristic_count`、`neutralize_failure_count`、`scheduler_exit_count`、`watchdog_trigger_count`、`watchdog_python_trigger_count`、`watchdog_js_trigger_count`（未采集为 `null`），并派生 `frame_drop_rate` / `frame_drop_percent` / `frame_drop_reasons`。
  - 新增口径：`event_loop_lag_ms` 为调度器实际唤醒相对期望唤醒时间的延迟；`frame_age_ms` 为决策就绪时帧龄；`bot_loop_hz` 为 Bot 主循环完成周期频率；`scheduler_tick_hz` 为调度器实际 tick 频率；`neutralize_failure_count` 统计回中失败/超时；`scheduler_exit_count` 统计调度器后台任务退出次数；**Watchdog 分列**：`watchdog_python_trigger_count` 统计 Python SafetyGuard Watchdog 触发次数（`watchdog_trigger_count` 保留为兼容别名），`watchdog_js_trigger_count` 统计浏览器侧 JS Watchdog（来源 `getState().watchdogTripCount`）；JS 侧未采集时该字段为 `null`（快照顶层 `watchdog_trigger_counts.js` 同步为 `null` 且 `js_collected=false`），表示**未知**而非 0，只有实际采集到 0 才报告数值 0；**OCR 缓存误命中**：`ocr_cache_false_hit_count`（兼容名）与 `ocr_cache_false_hit_heuristic_count` 都明确为**启发式估算**（粗粒度 16×9 缓存命中但 32×18 细粒度签名判定帧已变化的次数，不是 OCR 真值错误率），此类帧会被计为误命中并强制重新执行 OCR 而不返回旧缓存。
  - **采样入口统一**：`controller_dispatch_latency_ms` 与 `browser_apply_latency_ms` 只在 `PerformanceMonitor.record_dispatch_applied()` 统一采样（`record_timeline()` 对 `action_applied=true` 记录也委托该入口）；调度器每次成功写入只采样一次，避免带时间线写入被重复计数；每次成功写入（包括活跃动作重复保活 / 手动按键派发）各计 1 个样本。`estop_latch_latency_ms` 样本量以 `count` 保留并在 `status.estop_latch_latency_sample_count` / `snapshot.estop_latch_latency_sample_count` / KPI `sample_size` 中给出。
  - 系统资源：`cpu_process_percent`、`memory_process_mb`、`memory_total_mb` / `memory_used_mb` / `memory_percent` 由标准库采集（Windows `ctypes`，POSIX `/proc`）；GPU 通过可选 `pynvml` 探测，不可用时 `gpu_utilization_percent=null` 且以 `gpu_note` 如实标注降级原因。
  - `stale_frame_count`：决策就绪时观测年龄超过 `stale_frame_threshold_ms`（默认 500 ms）的帧计数；`stale_action_executed`：`action_applied=true` 且 `observation_age_ms` 超过同一阈值的动作计数（目标 0）。帧丢弃来源：浏览器断连、采集器不可用、采帧后会话切换。
  - `incorrect_expiration_count`：调度器 `_record_expiration()` 仅在“未完成动作 + 实际超过 `decision_deadline`”时计入 `expired_plan_count`，其他情况计入 `incorrect_expiration_count`（目标 0）。
  - `combat_vision_latency_ms` 与 `decision_latency_ms` 仅在战斗阶段计入（`BrotatoPotentialFieldBot.decide()` 通过 `BotTelemetry.vision_ms / decision_ms / ocr_inference_ms / ocr_inference_ran` 上报）；`decision_latency_ms` 为战斗感知之后的本地策略耗时；`ocr_inference_ms` 只在 RapidOCR 真正执行推理时记录（缓存命中/空白帧跳过不计）。
- **KPI 目标与评估口径**（`GET /api/metrics` 的 `kpis` 字段逐项给出 `observed/status(pass|fail|insufficient_data)`）：延迟类按 **P95** 评估，Capture FPS 按 **P50（中位数）** 评估，计数类按累计值评估：
  | KPI | 目标 | 指标 |
  | :--- | :--- | :--- |
  | Combat Capture FPS | ≥ 25 | `capture_fps.p50` |
  | Bot Loop | ≥ 25 Hz | `bot_loop_hz.p50` |
  | Scheduler Tick | ≥ 60 Hz | `scheduler_tick_hz.p50` |
  | Combat Vision | P95 ≤ 30 ms | `combat_vision_latency_ms.p95` |
  | Decision | P95 ≤ 10 ms | `decision_latency_ms.p95` |
  | Controller Dispatch | P95 ≤ 15 ms | `controller_dispatch_latency_ms.p95` |
  | Local Pipeline | P95 ≤ 100 ms | `local_pipeline_latency_ms.p95` |
  | Scheduler Jitter | P95 ≤ 10 ms | `scheduler_jitter_ms.p95` |
  | E-STOP 逻辑锁存 | P95 ≤ 50 ms | `estop_latch_latency_ms.p95` |
  | 正常通信下回中确认 | P95 ≤ 150 ms | `estop_neutralize_latency_ms.p95` |
  | Stale Action Executed | = 0 | `counters.stale_action_executed` |
  | Incorrect Expiration Count | = 0 | `counters.incorrect_expiration_count` |
- **统计聚合口径**：`MetricAggregate` 使用有界滚动窗口（默认每指标最近 4096 个样本）计算 Average / P50 / P95 / P99（线性插值分位数）及 min / max / last；`count` 为累计观测数。
- **重要口径说明**：`Local Pipeline Latency` 仅统计**本地发起采集请求（T0，Python 调用 `capture()` 的时刻，不是视频帧就绪）→ 浏览器虚拟手柄应用（T5）**的耗时，**不包含 Xbox 主机渲染、WebRTC 编解码与网络回传**，不能当作主机侧端到端延迟；“回中确认”仅确认浏览器端虚拟手柄状态，不等于 Xbox 主机已确认应用输入。
- **重连口径（必须分列报告）**：`/api/browser/reconnect` / `ensure_browser()` 重建的是**浏览器与控制会话**（`browser_connected=true`、`browser_reconnect_count`、`session_generation` 递增、`neutralization_confirmed=true`），**不代表 Xbox 视频流已实际恢复**。新浏览器进程通常停在 Remote Play 主机列表页，Bot 遥测 `phase=idle` / `note=no-video-stream`、无有效视频帧；必须由用户点击主机卡片重新进入串流才能恢复视频。因此报告与验收必须分开报告「控制会话重建」与「视频实际恢复（有持续新帧 / 非 idle）」两项，不得用前者替代后者。页面被外部意外关闭时，在途写入超时/取消可能产生 `neutralize_failure_count` 与 `scheduler_exit_count`（调度器连续失败安全退出、队列清空、`running=false`）；服务随后自动重建会话，回到 `neutralization_confirmed=true` 且调度器可重新启动、不重放旧动作，此前失败的旧写入不会继续驱动手柄，最终安全状态为 `PAUSED/STOPPED`（`estop=false`、`neutralization_confirmed=true`）。
- **Web 接口与控制台**：
  - `GET /api/metrics`：返回完整指标聚合、计数、帧丢弃率、KPI 对比、系统资源占用与口径说明。
  - `GET /api/metrics/timeline?limit=N`：返回最近 N 条 Pipeline Timeline 记录。
  - `GET /api/metrics/export/json`：导出 JSON（`snapshot` 聚合/KPI/系统指标 + `timeline` 明细），响应头 `Content-Disposition: attachment`。
  - `GET /api/metrics/export/csv`：导出 Timeline CSV（列：`frame_id, decision_id, control_generation, session_generation, capture_ms, vision_ms, decision_ms, scheduler_wait_ms, controller_dispatch_ms, observation_age_ms, action_applied, t0_ts..t5_ts, recorded_at_ts, drop_reason, ocr_ms, browser_apply_ms, frame_age_ms, clock_source`），响应头 `Content-Disposition: attachment`。
  - `GET /api/metrics/export/summary.csv`：导出汇总 CSV（列：`metric, count, avg, p50, p95, p99, min, max, last`），提供每个时序指标的 P50/P95/P99；JSON 导出的 `snapshot.metrics` 同样包含 P50/P95/P99。
  - 导出数据只存在于 HTTP 响应中，不写入仓库跟踪文件。控制台 `index.html` 新增「📊 性能监控（Phase 2.0B）」卡片，展示 Capture FPS / Local Pipeline P95 / Combat Vision P95 / Decision P95 / Dispatch P95 / Jitter P95、Bot/调度频率、事件循环延迟、帧龄、浏览器应用耗时、帧丢弃率、陈旧帧、Stale Action、误过期、OCR P95、OCR 缓存误命中、E-STOP 锁存/回中延迟、回中失败、Watchdog、调度器退出、重连次数、CPU/内存/GPU 及 KPI 通过状态，并提供「⬇ 导出 JSON」「⬇ 导出 CSV」「⬇ 导出指标 CSV」按钮。
- **2026-12-29 实机 Baseline 解读口径**：历史报告中的指标口径按本文更新执行——`T0` 为 **Python 发起采集请求时间**（原报告表述的“帧就绪”仅指采集请求发起语义，历史实测数据未做修改）；Watchdog 需同时报告 Python 侧与 JS 侧（本次仅 Python 侧可采集为 0，JS 侧未采集应标为未知而非 0）；OCR 缓存误命中为启发式估算；急停锁存延迟必须附带样本量 n；重连需分开报告控制会话重建与视频实际恢复。本次实机在尝试人工点击主机卡片恢复串流时页面/浏览器意外关闭，期间的两次回中失败与调度器退出属于异常关闭下在途控制 I/O 失败/取消触发的安全保护路径（调度器退出后队列清空、不再驱动手柄，随后自动重建会话并恢复 `neutralization_confirmed=true`），最终停在 `PAUSED` 安全状态，不代表命令残留。
- **Baseline 采集场景（真实 Baseline 待用户在正常桌面会话登录 Xbox Remote Play 后采集）**：
  1. 浏览器连接 Bot 停止（无 Bot 循环，仅串流画面与连接状态）
  2. Solo 战斗 OCR OFF
  3. Solo 战斗 OCR ON
  4. 商店与升级界面
  5. 2P 合作战斗
  6. 断流 / 重连 / 急停
  前提：必须在**正常桌面会话**（非 SSH Session 0 / 无头虚拟会话）采集（红线 5）；用户本人在浏览器中登录 Xbox Remote Play 并连接主机；每个场景稳定运行约 30–60 秒后导出 JSON/CSV；请求 `http://127.0.0.1:8080` 的脚本必须绕过系统代理（如 `urllib.request.ProxyHandler({})` / `curl.exe --noproxy "*"`）；采集结束后在 `GET /api/metrics` 核对 `kpis` 与 `notes`，导出文件仅保存在本地（勿提交到仓库）。

---

## 5. 后续分阶段开发路线图（严格按评审顺序）

> **前置说明**：启动 Phase 2 前，请先确认 Phase 1.1（`6215844`）复验结论；若评审有细项修改，优先闭环并回归后再推进下一阶段。

### Phase 2.0 — 端到端性能监控与 Baseline 采集（**必须先于 OCR 异步化**）
> 原则：先在未做异步化前采集一份正常桌面会话的客观 Baseline，再做优化以量化收益。
- **2.0B 基础设施已落地（见 4.4）**：Pipeline Timeline T0–T5（含采集起止、视觉、OCR、决策、调度、浏览器应用时间与时钟来源）、时序指标 + 事件循环延迟/帧龄/丢帧/OCR 缓存误命中/回中失败/调度器退出/Watchdog 触发次数、Average/P50/P95/P99 聚合、Bot 25 Hz 与调度 60 Hz 等 KPI 对比、Web Console 展示与 JSON/Timeline CSV/Summary CSV 导出接口及按钮。
- **真实 Baseline 待采集**：必须在正常桌面会话（红线 5）且由用户在浏览器登录 Xbox Remote Play 后按 4.4 列出的 6 个场景采集；本轮未进行实机串流。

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
# 严格语法检查与全量回归（当前基线 145 passed；历史基线 90/112/133 passed）
.\.venv\Scripts\python.exe -W error::SyntaxWarning -m py_compile src\xbox_ai_player\capture\browser_capture.py src\xbox_ai_player\controller\scheduler.py src\xbox_ai_player\web\manager.py src\xbox_ai_player\web\server.py
.\.venv\Scripts\pytest.exe -v

# 离线实机帧基准回归
.\.venv\Scripts\python.exe scripts\verify_v5_real_frames.py

# 启动本地 PC Web 控制台 + 原生 Edge 串流（默认安全暂停）
.\.venv\Scripts\python.exe scripts\run_local_windows.py
```
