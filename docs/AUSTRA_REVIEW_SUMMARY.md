# Xbox AI Player (`xbox-ai-player`) 项目现状、核心问题与改进方向（Review Request）

## 1. 项目目标与当前架构

- **核心目标**：在不依赖云端大模型、无法修改 Xbox 主机或读取游戏内存的纯黑盒条件下，自主完成《土豆兄弟 (Brotato)》全流程操作：赛前选角色/武器/难度 → 波间升级与商店构筑 → 战斗走位与躲弹幕 → 单人 Wave 1→20 通关及 2P/3P/4P 本地合作。
- **当前部署与控制链路**：
  - 硬件：黑群晖 NAS（星际蜗牛 D 款，Intel Celeron J1900 4 核 / 4GB RAM，DSM 6.1.7，无独显 / 无 NPU）。
  - 容器：`xbox-ai-partner`（单容器集成 Playwright Chromium 打开 Xbox Remote Play WebRTC 串流 `960×540` + `inject_gamepad.js` 注入虚拟手柄 `navigator.getGamepads()` + `Xvfb/x11vnc/noVNC` + FastAPI 手机控制台 `8080`）。
  - 策略引擎：纯本地 NumPy / Pillow 视觉脚本 `src/xbox_ai_player/bots/brotato_bot.py`（约 3,890 行），运行帧率受限于 J1900 CPU，实测约 `8–13 Hz`。
- **算法来源**：战斗走位逻辑移植自开源 PC Mod `SZMods-PotatoBot/arena.gd`（17/18 方向 Continuous-CPA 连续最近会遇点预测 + 118px 材料聚类 + 墙角逃逸 + 队友间距排斥）。**关键差异**：PC Mod 直接读取 Godot 内存实体坐标与属性，而 Xbox 端只能从 `192×108` / `640×360` 画面像素用启发式规则反推状态。

---

## 2. 迭代进展与实测量化数据（v3.9 → v4.4）

| 版本 / 任务 | 最高波数 / 结局 | 性能（NAS J1900） | 核心成果与暴露问题 |
| :--- | :--- | :--- | :--- |
| **v3.9 (`XBOX-001`)** | 单人 **Wave 9** | `med_ms 12.5–14.0 ms` | 跑通战斗走位与基本买店；暴露赛前选人/选武器/选难度漏识别、闲置断流黑屏误判为商店。 |
| **v4.1 (`XBOX-002`)** | 单人 **Wave 4**（`SHOP_STALL`） | `med_ms 22.28 ms` | 赛前全自动选单成功（从结算页 12s 选完 `Well-Rounded + SMG + Danger 0`）；但卡死在武器 `Recycle (+8) / Cancel` 弹窗，全帧解码拖慢耗时。 |
| **v4.2 (`XBOX-003`)** | 单人 **Wave 8** ×2 局（`RUN_OVER`） | `med_ms 16.04–16.16 ms`，`p95 25–33 ms`，`max 42–64 ms`，`med_hz 12.4–12.9` | 弹窗自动按 `B` 与懒解码生效（无 `SHOP_STALL`）；但两局均止步 Wave 8（死因 `Baby Alien` / `Bruiser`）。实机取证发现：6 武器槽混入近战 `Spear`、属性严重失衡（`Armor=0, Life Steal=0, Attack Speed=-7%`）、Xbox 主界面 Dashboard 被误判为结算页乱按、英文近战武器漏判、多跳 `DPAD_UP` 刷店失败攒料。 |
| **v4.3 → v4.4（2P 合作实测）** | 2P 合作进入 **Wave 4–5** | 合作多队友扫描 `~29–32 ms` | 实机暴露两处视觉硬伤：① `_detect_player_ring` 误锁右上角 2P 橙色材料 HUD 图标 `(0.929, 0.153)`，导致战斗直冲左下角贴墙不动；② `960×540` 实机 `取消` 按钮位于 `y=0.87..0.92`，超出旧弹窗框导致 114 金币卡店。修补后 Wave 4 2P 恢复正中锁人与自动买/准备进战；但 3P/4P 与合作选人/选武器尚未在实机完成闭环。 |
| **v4.4 (`XBOX-004`, 17:29)** | 单人 **0 波**（`MENU_IDLE` 12s 看门狗停机） | `med_ms 15.54 ms`，`52/52` 单测全过 | **离线复算根因**：中文界面左上角「返回」胶囊比英文 `"Back"` 窄，暗像素占比 **`0.44`（阈值 `0.45`，仅差 `0.01`）**，直接导致 `pre_run_menu` 漏判为 `menu_idle-safe`，未进入 Wave 1。 |

---

## 3. 核心痛点与结构性根因

1. **像素阈值打地鼠，极度脆弱且无法泛化**
   - `brotato_bot.py` 已膨胀至 ~3,890 行纯 RGB 掩码与硬编码区域比例。任何微小扰动都会直接触发停机或卡死：中/英文 UI 胶囊宽度差 `0.01`、浏览器裁剪/分辨率 `2%` 偏差、新武器/道具图标、2P/3P/4P 分屏列宽差异、Xbox Dashboard / 断流弹窗等。
   - **测试失真**：52 条合成单元测试全绿，但实机一换语言/场景/分辨率就会翻车。

2. **菜单与构筑完全缺乏语义理解（单人长期止步 Wave 8 的根本原因）**
   - 当前无 OCR、无图标模板匹配，只能靠像素颜色猜“是不是远程武器 / 哪张升级卡更优”。
   - 无法读取自身实时属性面板（生命/护甲/闪避/吸血/攻速/远程伤害/收获），也无法读取商品名称、价格、正负词条和武器合成状态。
   - 无法真正执行 `Well-Rounded 6×SMG` 元攻略构筑，也无法识别 `Mutant`（-60% XP / +50% 价格）等负面陷阱道具或 `Spear` 等近战混装，导致 Wave 8 输出与生存双崩。

3. **战斗视觉在 `192×108` 下信息严重丢失，叠加 J1900 算力瓶颈**
   - 靠颜色掩码区分红叉 / 紫怪 / 暗红壮汉 / 绿材料，无法识别怪种（冲锋 / 远程 / 治疗 / 精英 / Boss），在爆炸闪白、高密度怪潮及多人同屏遮挡下极易误判或漏检。
   - J1900 上 Chromium WebRTC 已占用大量 CPU，留给视觉推理的预算仅 `~12–16 ms`（单人） / `~30 ms`（合作），控制频率只有 `8–13 Hz`，再叠加 WebRTC 与虚拟手柄延迟，闪避反应严重滞后。

4. **串流与状态恢复链路脆弱**
   - Xbox Remote Play 依赖非大陆出口登录，若代理抖动或闲置断流，容易落入离线页 / 区域限制页 / Quick Resume 切回 Xbox Dashboard，缺乏健壮的 UI 状态机与自愈恢复。

---

## 4. 希望 Austra Review 并给出建议的 5 个关键方向

1. **方向 A：算力解耦（薄网关 vs 迁移至本地 PC / Intel iGPU/NPU）**
   - 是否应放弃在 J1900 上硬跑视觉推理？是将 J1900 降级为纯推流/虚拟手柄网关、把感知与决策迁到带 Intel Core Ultra iGPU/NPU 的 PC，还是直接整套迁至 PC 上跑 OpenVINO？
2. **方向 B：菜单 / 商店彻底去 RGB 化 →「图标模板匹配 / pHash + 轻量本地 OCR」**
   - Brotato 菜单是高度确定性的 2D 图标与文字，静态帧允许 `100–300 ms` 延迟。能否直接提取 PC 版图标素材库做确定性模板/pHash 匹配，配合轻量本地 OCR（如 RapidOCR / PaddleOCR ONNX / OpenVINO）完整读取属性面板和 4 张商品卡，从而 1:1 复刻 `SZMods-PotatoBot/build.gd` 的构筑与买店逻辑？
3. **方向 C：战斗感知升级为轻量目标检测（YOLOv8n/v11n INT8 on OpenVINO）+ 自动标注**
   - 能否利用 PC 版 Brotato + `SZMods-PotatoBot` 读内存自动导出数千帧带精确 bounding box 的训练数据（`player / teammate / enemy_type / bullet / spawn_x / loot / fruit / crate`），零人工标注训练一个端侧 `<10 ms` 的检测模型，彻底替代脆弱的颜色掩码？
4. **方向 D：快慢双环混合架构**
   - 战斗环：`30–60 Hz` 目标检测器 + 现有 Continuous-CPA 连续轨迹规划；
   - 菜单与异常环：图标匹配 + OCR 为主；遇到未知弹窗 / Xbox Dashboard / 断流页等长尾场景时，再触发本地小尺寸 VLM（如 2B–4B OpenVINO）做语义兜底。
5. **方向 E：采集与控制链路替代方案**
   - 对比当前 `Playwright + Xbox Remote Play WebRTC + JS 注入虚拟手柄` vs `USB HDMI 采集卡 + USB HID 硬件手柄模拟` 在端到端延迟、稳定性、分辨率与部署成本上的性价比与取舍。

---

## 5. 附：关键代码与证据路径（本地仓库 `xbox-ai-player`）

- 核心策略脚本：`src/xbox_ai_player/bots/brotato_bot.py`（~3,890 行）
- 手机控制台：`src/xbox_ai_player/web/index.html`
- 部署与黑匣子看门狗：`scripts/minimax_deploy_and_run.py`
- 单元测试：`tests/test_brotato_and_web.py`（52 条用例）
- 实测报告与黑匣子证据：`logs/xbox001/`、`logs/xbox002/`、`logs/xbox003/XBOX-003_STATUS.md`、`logs/xbox004/wave20_run.log`、`logs/xbox004/end_state_raw.jpg`
- 历史任务卡：`docs/tasks/XBOX-001.md` ~ `docs/tasks/XBOX-004.md`

请帮忙 review 以上架构与卡点，看看优先级和落地路线怎么选最合适，感谢！
