# 脚本 API：读取 + 操作（模拟真人玩家）

状态：**已实现，未联机实测**。读取路径沿用已跑通的 `javaagent`；操作沿用 bridge
命令通道（`delegate/move/build/train/upgrade`）。客户端席位是否被接受，取决于
agent 启动时的 `allowMultiplayer=true`（`CommandPolicy.multiplayerCommandAllowed`），
不要求房主。

## 1. 架构

```
            读：NDJSON 观测                操作：命令（正常玩家指令）
游戏实例(agent) ───────────────▶ 脚本(Pilot) ───────────────▶ 同一实例的本地玩家
   ▲                                                              │
   └──────────── 只读反射内存，不改游戏状态 ◀────────────────────┘
```

- 脚本运行在**它要操控的那个游戏实例旁边**：房主实例 = 控房主；客户端实例 = 控该客户端。
- 命令是该玩家自己的普通指令，由原版游戏广播，联机同步，不换玩家对象、不改校验和。
- 客户端只能读到客户端本地数据（战争迷雾、未同步的敌方生产队列看不到），与真人一致。
- 一台机器可跑多个实例：每个实例用不同的 `port` 和 `adminDir`（见
  `tools/launch_instance.ps1`），每个实例只允许一个脚本连接。

## 2. 读

```python
from bridge.pilot_api import Pilot
pilot = Pilot().start()          # 默认 127.0.0.1:41234
pilot = Pilot(port=41236).start()  # 客户端实例
pilot.describe()                 # {match, game_s, seq, funds, own, mobile, buildings, enemies}
obs = pilot.observe()            # 完整 Observation（own / allies / enemies / funds / map）
pilot.units(mobile=True)         # 自己的机动单位
pilot.buildings()
```

`obs.allies` 是同队队友（联机时才有）。`pilot.link.multiplayer_allowed` 是握手时
agent 上报的 `allowMultiplayer`，连接后即可判断客户端能否下指令，不必等第一条命令失败。
注意 `match_id` 是各实例本地编号（`match-1`…），不能当作跨实例的对局标识。

单位观测里带 `available_actions`、`action_details` 和 `production_queue`。每个动作
detail 现在包含 `id`、`target_type`、`building`、`produces_unit`、`upgrade`、`cost`、
`available`，建筑目标另有 `footprint`。

- `upgrade: true` 表示这是升级动作；`cost` 是该动作的价格。
- 编译内置的工厂 T2 升级（动作 id `110`）和激光防御升级（id `102`）的 `target_type`
  是 `null`——它们原地升级，不换成另一个建筑 id。这类动作现在也会出现在观测里，
  用 `upgrade: true` 识别。
- 动作 id 一律从观测里查，不要硬编码。

## 3. 操作

```python
ids = [u.unit_id for u in pilot.units(mobile=True)]
pilot.delegate(ids)              # 先委托，再下指令（agent 要求）
pilot.move(ids, 40, 60)          # 格子坐标

pilot.build([builder_id], "extractorT1", 12, 13)   # 自动查动作 id/footprint
pilot.train(factory_id, "c_tank")
pilot.upgrade(extractor_id, "extractorT2")
# 无目标类型的原地升级：按动作 id 指定（工厂 T2 / 激光防御）
pilot.upgrade(land_factory_id, action="110")
```

每次调用都会：

- 用最新观测校验单位 id / 动作可用性；
- 对 `build/train/upgrade` 的目标单位自动补一次 `delegate`（agent 对所有指令都要求先委托）；
  自动委托的回执在 `pilot.last_delegation`，不额外占用调用方的事务；
- 生成 `request_id`、`task_id`、`basis`、有效期（默认 10 游戏秒）和 `base_seq`；
- 返回真实回执；失败抛 `PilotError`，附 `receipt.detail`（不含密钥）。

实机（2026-11-28，战役 l010）已验证五个动词都会被游戏接受。注意 agent 的确认窗口只有
2 游戏秒：`build` 的建造者还在走路、或升级队列尚未变化时，回执会是
`error=acceptance_unconfirmed` + `command_submitted=true`。这表示**指令已提交但未在窗口内
核实**，不是拒绝；之后应看观测里建筑/队列是否变化。`unit is missing/dead` 表示单位在
计划与发送之间阵亡，重发无意义，跳过即可。批量移动/建造可传 `skip_missing=True`
自动剔除已阵亡单位。

## 4. 客户端机器人（模拟真人加入测试服）

1. 正常开一个房（房主实例，agent 端口 41234）。
2. 另起一个客户端实例：

   ```powershell
   powershell -ExecutionPolicy Bypass -File tools\launch_instance.ps1 -Port 41236
   ```

   在该实例里用正常 UI 加入房间（或 direct join 码），选一个玩家槽位。
3. 脚本用 `Pilot(port=41236)` 连它：观测、下指令。房主眼里这就是一个普通玩家。
4. 你自己再用另一个客户端加入同一个房间，和机器人同场操作。

## 5. 延迟与节奏

- 通信是本机回环 NDJSON，命令往返在毫秒级；RTS 的决策节奏按 1~2 秒一次足够。
- 不要每帧重复下同一指令：`move/build/train` 都是真实指令，重复会叠加。

## 6. 已知限制

- 客户端席位尚未实测（需要一局联机验证 `allowMultiplayer` 下的命令是否被接受）。
- `build` 已按 agent 的 `BuildPayload` 契约发送：单个建造者用 `builder`+`x/y`，多个用
  `builders`+`target`，`footprint` 为 `[w, h]`；`train/upgrade` 的 payload 由观测推导，
  第一次实战仍需核对回执。
- `income` 目前恒为 `None`（agent 只上报资金，没有收入速率）；需要时用资金差分估算。
- 同机多实例共享 `preferences.ini`，退出时可能互相覆盖设置；对局本身不受影响。
- 没有 attack-move/stop/patrol 动词：目前 `move` 是普通移动，接敌会自动交火但不主动推进。
  需要的话再补动词（要先在运行时确认命令对象字段）。
