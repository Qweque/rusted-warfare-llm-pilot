# Rusted Warfare LLM Pilot

让大模型真正指挥 Rusted Warfare 即时战略对局：模型决定打什么、造什么、在哪打；系统只负责整理真实战况、校验权限、执行命令并回告真实结果。

## 现行指令（唯一来源）

- 工作纪律：`AGENTS.md`
- 当前进度与限制：`HANDOFF.md`
- 已确认原则：`docs/CONFIRMED.md`
- 设计草稿、历史归档、旧对局记录**不是**现行指令，不得自动照搬。

## 运行

```bash
# 构建游戏附件
bash agent/build.sh

# 离线检查（真机验证必须另做）
python -m unittest discover -s tests -v

# 启动：先挂 agent，再开桥接，最后游戏内开遭遇战
tools\run-with-agent.bat
python -u bridge/pilot.py --roles build --objective "当前目标"
```

- 桥接 41235，调试面板 8322，javaagent 41234。
- 只开当前需要的角色，不全员空等；没有实质变化就待命，不持续调用模型。
- 每局落在独立的 `matches/runs/run-.../`，旧文件不自动成为新任务。

## 硬约束（改代码前必须遵守）

- 没有模型授权不得产生游戏动作：不恢复固定开局、自动产兵/建造/升级/修理/侦察/回收/进攻/撤退。
- `accepted` 只表示游戏收下了动作，不等于建成/出厂/战斗完成；完工必须有真实观察证据。
- 一个单位同一时间只归属一支战队；一局只有一个游戏命令写入口。
- 所有位置用格子坐标，所有时间用游戏内秒。
- 每个动作必须带来源、任务、请求编号、依据战况、有效期限和真实结果。
- 密钥只从环境变量或忽略的密钥文件读，禁止打印、提交或写进测试报告；不要读取展示 `secret.toml`。

## 本机踩坑（会浪费大量时间）

- 系统 `javac` 是 1.8；跑测试先把 `C:\Program Files\Microsoft\jdk-21.0.7.6-hotspot\bin` 放进 PATH。
- 后台启动游戏必须 `Start-Process -WindowStyle Hidden`（见 `tools/restart_pilot_game.ps1`），可见窗口会被关掉导致 `exit()`。
- PowerShell 5.1 读无 BOM 的 UTF-8 脚本会吞行；`.ps1` 里只写 ASCII 注释。
- 游戏不接收 pyautogui 鼠标点击（悬停有效、点击无效）；菜单用「悬停 + Enter」。
- `bridge/rts/seats/pool.py` 的 `SeatPool.create` 有已知缺陷，运行时未使用，不要顺手依赖它。
- 嵌套 `claude -p` 的 `--model` 会被路由覆盖，项目设计的分层模型在本机不成立。

## 常用工具

`tools/batch_run.py`、`tools/campaign_loop.py`、`tools/ladder.py`、`tools/match_timeline.py`、`tools/cpu_wall.py`、`tools/study_replays.py`；RL 训练入口 `rl/train.py`，说明见 `rl/REAL_TRANSFER.md`。

## 大目录（不要整份读）

- `rl/runs/`（61G 录制与检查点）：已在 `.claude/settings.json` 里 deny，别整份读，用 `rl/train.py` 或脚本按需取。
- `matches/`、`agent/logs*/` 单个只有 KB~MB 级，可以 Grep/聚合，但别把整份日志塞进上下文。
- 代码约 114 个 `.py`（1.8MB）+ 18 个 `.java`；先 Grep 定位再分段读。

## 免责

仅用于单机/自用研究与逆向学习，与 Corroding Games 无关。禁止联机/商业用途。
