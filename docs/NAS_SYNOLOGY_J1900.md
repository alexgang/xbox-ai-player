# 黑群晖（星际蜗牛 D 款 / J1900）Docker 部署指南：土豆兄弟零延迟 AI 队友

本指南专为 **星际蜗牛 D 款（Intel J1900 4核 / 4GB 内存）+ 黑群晖 DSM 6.x/7.x** 优化，**全程不需要 Windows 电脑，运行《土豆兄弟》期间零 API 费用、延迟 < 30ms**。

---

## 一、专为星际蜗牛 D 款（J1900）做的 4 项性能调优

1. **低开销画布与显存**：虚拟桌面与浏览器视口默认采用 **`960x540` + 16-bit 色深**，把 J1900 软解 WebRTC 视频流的 CPU 压力降到最低。
2. **内存安全护栏**：`shm_size: 512m`（避免 Chromium 崩溃）+ `mem_limit: 1800m`（防止吃光 4GB 内存拖慢群晖套件）。
3. **纯 NumPy 毫秒级势场引擎**：《土豆兄弟》AI 走位采用 `160x90` 向量化计算，在 J1900 上单帧耗时仅 **~2–5ms**，CPU 占用不足 5%。
4. **千兆局域网直连**：`network_mode: host` 让容器与 Xbox 走同一家庭局域网 WebRTC 直连，不绕外网中转。

> **小提示**：星际蜗牛 D 款开玩时，建议不要同时用黑群晖跑 4K Emby/Plex 软件转码，以保证串流流畅。

---

## 二、Xbox 主机端 2P 双账号准备（一次性）

1. 在 Xbox 主机上：按西瓜键 → **设置** → **设备和连接** → **远程功能** → 勾选 **启用远程功能**。
2. 将你的主账号设为该主机的 **我的常用 Xbox（Home Xbox）**（免费共享已购游戏库和 XGP）。
3. 为 AI 新建/登录一个 **免费微软小号** 到主机上（并在小号下确认可远程游玩）。
   - 游玩时：**黑群晖容器里的浏览器登录 AI 小号**，你本人拿**真实 Xbox 实体手柄登录主号**在电视前本地加入《土豆兄弟》合作模式！

---

## 三、在黑群晖上部署 Docker（两种方法任选）

### 方法 A：SSH 一键构建部署（最稳、推荐）
1. 在群晖 **File Station** 中创建目录 `/volume1/docker/xbox-ai-player`，把整个 `xbox-ai-player` 项目文件上传进去。
2. SSH 登录黑群晖后执行：
   ```bash
   cd /volume1/docker/xbox-ai-player
   mkdir -p data/browser-profile data/custom_bots
   sudo docker compose up -d --build
   ```
   *(如果是较老的 DSM 6.x/7.1，把 `docker compose` 改为 `docker-compose`)*
3. 首次构建会下载基础镜像与 Chromium（约需 3–6 分钟，视网速而定）。完成后查看日志确认启动成功：
   ```bash
   sudo docker logs -f xbox-ai-partner
   ```
   看到 `Starting Xbox AI Mobile Web Console on http://0.0.0.0:8080` 即表示就绪！

### 方法 B：DSM 7.2+ Container Manager 图形界面
1. 将项目文件放到 `/volume1/docker/xbox-ai-player`。
2. 打开 **Container Manager** → **项目** → **新增**，路径选择 `/volume1/docker/xbox-ai-player`，会自动识别 `docker-compose.yml`，点击构建并启动即可。

---

## 四、首次使用 & 躺沙发手机开玩流程

### 第 1 步：用手机/电脑打开 noVNC 登录微软小号（只需做一次）
在浏览器访问：
```
http://<你的黑群晖局域网IP>:6080/vnc.html
```
1. 点 **Connect**，你会看到容器里已自动打开 `https://www.xbox.com/remoteplay`（左下角还有绿色虚拟手柄 HUD）。
2. 登录 **AI 的微软小号**，点击你的 Xbox 主机建立 Remote Play 串流画面。
3. 确认画面出现 Xbox 桌面后，**直接关掉 noVNC 网页即可**（登录态已永久保存在 `/volume1/docker/xbox-ai-player/data/browser-profile`）。

### 第 2 步：在电视上打开《土豆兄弟》进入双人合作
1. 你拿起真实 Xbox 实体手柄，打开《土豆兄弟》→ 开始游戏 → 勾选 **合作模式（Co-op）**。
2. 手机打开 NAS 控制台：
   ```
   http://<你的黑群晖局域网IP>:8080
   ```
3. 在手机页面的 **「商店/选人快捷手柄按键」** 里点一下 **A**，让 AI 的 2P 土豆加入选人并选好角色！
4. 看一眼电视上 **2P 土豆脚下的光环颜色**，在手机页面的 **「2P 角色光环颜色」** 下拉框里选成对应颜色（如青色/蓝色/黄色）。

### 第 3 步：点击「▶ 启动土豆兄弟 Bot」，开爽！
- **战斗波次中**：AI 以本地毫秒级人工势场自动风筝走位、躲避地面红叉刷怪点与子弹、避开墙角、安全时顺路吃绿色材料与回血水果；
- **随时语音/按钮指挥**：在手机网页点 **🛡️ 保守躲避**、**💎 疯狂吃材料**、**🎯 回中间**，或点麦克风 🎤 直接说中文指令；
- **波次结束逛商店**：Bot 会自动识别商店界面并停住等你，你可以直接点手机上的 **方向键 + A / X** 帮 AI 买完武器点准备，或者勾选 **「商店界面自动按 A 确认/准备」** 全自动冲波次！
- **急停保护**：任何时候点顶部红色 **🛑 急停** 都会立刻归零摇杆与所有按键。

---

## 五、后续如何让 Gemini 帮你升级/新增本地策略？

你可以把新策略脚本（继承 `LocalBotPolicy` 并提供 `create_bot()` 函数）放到黑群晖的：
```
/volume1/docker/xbox-ai-player/data/custom_bots/my_bot.py
```
然后调用热重载接口 `POST http://<黑群晖IP>:8080/api/bot/reload`（传 `{"filename": "my_bot.py"}`），无需重启 Docker 容器即可热切换新策略！
