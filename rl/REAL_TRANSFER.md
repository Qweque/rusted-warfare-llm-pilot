# 模拟器策略接入真机（设计稿）

> 状态：**设计稿，未实现、未真机验证**。模拟器 `rl/sim.py` 训练出的策略要在真机
> （含联机、非房主）里跑，需要把 16 种宏观动作翻译成 bridge 的 `build/train/move`
> 命令。本文只固定接口和已知差距，代码落地前不要当作现行实现。

## 1. 观测映射

真机侧每 2 秒取一次 `snapshot`（`StateSnapshots.java`），按下列规则拼成策略输入。

标量 16 维（`rl/sim.py:_observe_player`）：

| # | 含义 | 真机来源 |
|---|------|----------|
| 0 | 己方资金 / 2000 | `team.funds` |
| 1 | 对局时间 / 600 | 当前游戏秒 |
| 2–7 | 己方 fabricator/extractor/factory/turret/tank/artillery 数量 | `own` 里按 `type` 统计，分母同模拟器 |
| 8–13 | 敌方同类数量 | `visible_enemies`（注意：受战争迷雾限制） |
| 14 | 己方击杀价值 / 4000 | 需要累计：把消失的敌方单位按价格记账 |
| 15 | 己方损失价值 / 4000 | 同上 |

网格 5×8×8：己方单位 / 敌方单位 / 己方建筑 / 敌方建筑 / 空闲资源点。
真机 tile 坐标（`unit.x/y`）除以 `map.width/8`、`map.height/8` 落到格子。
资源点用 `resources` 字段，已被采集器占用的要剔除。

**朝向归一化**：模拟器对 2 号位（owner 1）做 180° 旋转。真机里以「自己的出生点
在左」为准判断是否需要 `x -> W-x, y -> H-y`。

## 2. 动作映射

策略每 2 秒同时给出 `(econ, army)`：

| 策略动作 | 含义 | bridge 命令 |
|----------|------|-------------|
| econ 1 | 造采集器 | `build`，`builder_ids`=空闲 fabricator，`grid`=最近空闲资源点 |
| econ 2 | 造工厂 | `build`，基地靠后方的空位 |
| econ 3 | 造炮塔 | `build`，基地靠敌方一侧的空位 |
| army 1 | 产坦克 | 对每个工厂发 `train` |
| army 2 | 产火炮 | 对每个工厂发 `train` |
| army 3 | 进攻 | `move`，所有战斗单位 → 敌方基地格 |
| army 4 | 防守 | `move`，所有战斗单位 → 己方基地格 |
| econ 0 / army 0 | 不操作 | 不发命令 |

命令 JSON（字段见 `CommandRequest.java`）：

```json
{
  "type": "command",
  "request_id": "policy-<seq>",
  "task_id": "rl-macro",
  "actor": "commander",
  "verb": "build",
  "created_game_s": 123,
  "valid_until": 125,
  "base_seq": 4567,
  "match_id": "<snapshot.match_id>",
  "payload": {
    "builder_ids": [12345],
    "action": "<该兵种 build 动作 id>",
    "building": "<目标建筑 type id>",
    "grid_x": 20, "grid_y": 24,
    "footprint": {"..." : "来自 action_details"}
  }
}
```

`action` / `building` / `footprint` 必须与真实动作一致，`GameCommands.build()`
会校验（builder 是否有该 action、footprint 是否匹配）。因此**动作 id 不能硬编码**，
要从 snapshot 的 `actions` / `action_details` 里按当前阵营/模组查表。

`train` 用 `{"factory": <id>, "action": "<产兵动作 id>"}`，`move` 用
`{"unit_ids": [...], "grid_x": gx, "grid_y": gy}`。

## 3. 控制循环

```
loop every 2s:
    snap = snapshot()                 # 己方/可见敌方单位、资金、地图
    obs  = build_observation(snap)    # 上文 16 标量 + 5x8x8
    (econ, army) = policy.act(obs)
    send bridge commands (single writer)
```

约束（`AGENTS.md`）：一个对局只能有一个命令写入口；每条命令带 request/task、
依据战况、有效期和真实结果；不得自动产生授权之外的动作。

## 4. 已知差距（必须先解决再谈真机）

1. **战争迷雾**：模拟器是全知视角，snapshot 的敌方只有 `visible_enemies`。
   策略会看到分布外输入。方案：模拟器加迷雾 / 只用最近一次可见位置。
2. **经济数值不同**：模拟器把 `credits=8/30tick` 放大成 20/秒，真机采集器还有
   T2/T3。学到的「几个采集器够用」这类阈值不能直接迁移，需要少量在线微调。
3. **动作粒度**：真机可以微操（走位、修理、回收），模拟器只有宏观 16 招。
   真机验证时只用这 16 招，不要混入脚本微操，否则无法判断模型本身。
4. **建造位置**：模拟器的 `_site_for` 是格子搜索；真机要找空闲 footprint 并
   传 `grid_x/grid_y`，失败要重试或换点。
5. **非房主**：客户端只能通过命令通道操作自己的槽位（见
   `CommandPolicy.multiplayerCommandAllowed`），不能用内置 AI 接管（会 desync）。

## 5. 下一步

1. 在真机单人局里先跑「只造采集器 + 造厂 + 产坦克 + 进攻」四招，验证命令链路和
   坐标换算。
2. 用 `rl/inspect_game.py` 的同类时间线记录真机状态，和模拟器逐项对齐。
3. 迷雾/经济差异处理完，再做 1v1 联机验证。
