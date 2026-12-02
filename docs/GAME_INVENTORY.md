# Rusted Warfare 游戏资料全量扫描

扫描日期：2026-11-30。机器可读版本：`rl/game_catalog.json`（126 个 ini 单位、38 条升级、131 个实测动作、53 个编译内置单位）。

## 0. 结论

- **建筑升级确实存在，而且远不止机器人现在用的那几种。** 陆厂/空厂/海厂都能升 T2，动作 id 都是 `110`，价格 2000/1500/2000；激光防御升级动作 id 是 `102`，价格 2000。
- **这四个动作目前对机器人不可见**：agent 的 `actionDetails` 在 `target_type == null` 时直接丢弃；pilot API 的 `upgrade` 又只按 `target_type` 查动作。所以模型从来没有机会点它们。
- 其余升级（炮塔 T2/T3 与四种炮种、防空 T2/T3/Flak、采集器 T3、机械厂 T2、制造机 T2/T3、前哨 T2）在观测里是有 target 的，但动作空间只有 17 类 econ，映射也只覆盖采集器/工厂/炮塔三类，实际从未使用。
- 实测机器人历史决策日志中，升级动作只有：`extractorT2_0` 3009 次、`extractorT3_0` 2165 次、`c_antiAirTurretT2_0` 52 次；**工厂升级、炮种选择、激光防御、前哨、制造机升级均为 0 次**。
- 陆厂升 T2 后真实解锁 9 个单位（heavyTank/heavyHoverTank/hovercraft/c_laserTank/missileTank/plasmaTank/heavyArtillery/combatEngineer/c_mammothTank）；空厂升 T2 后解锁 8 个。没升 T2 的工厂永远看不到这些按钮。

## 1. 扫描来源

| 来源 | 内容 |
|---|---|
| `game-lib.jar`（CFR 0.152 反编译，1698 个 class） | 内置单位类型、价格、升级成本、升级动作类、内置 AI 代码 |
| `assets/units/**/*.ini`（132 个文件，126 个有 name） | classic 阵营单位属性、`[action_upgrade]`、`canBuild_*`、`builtFrom_*`、`[ai]` 权重 |
| `assets/translations/Strings.properties` | 247 个 `units.*` 名称/描述、升级文案、动作文案 |
| `rl/runs/**/session-*.jsonl`（182 场录像） | 实际动作 id、target_type、所属建筑、可用性、生产/建造关系 |
| 机器人决策日志 `*-bot/session-*.jsonl` | 我方实际发过的升级动作（用于覆盖差距） |

反编译全文在 `C:/Users/Qweque/game-scan/src`（仓库外），jar 解包在 `C:/Users/Qweque/game-scan/jar`。

## 2. 升级全表

### 2.1 工厂与经济建筑

| 建筑 | 升级到 | 动作 id | 成本 | 说明 |
|---|---|---|---|---|
| landFactory | landFactory T2 | `110`（隐藏） | 2000 | 解锁 9 个 T2 陆军单位，见第 3 节 |
| airFactory | airFactory T2 | `110`（隐藏） | 1500 | 解锁 8 个 T2 空军单位 |
| seaFactory | seaFactory T2 | `110`（隐藏） | 2000 | 解锁 6 个 T2 海军单位 |
| mechFactory | mechFactoryT2 | `mechFactoryT2_2` | 4000 | T2 机械厂解锁 5 个 T2 机甲 |
| extractorT1 | extractorT2 | `extractorT2_0` | 1400 | 收入 +4/s |
| extractorT2 | extractorT3 | `extractorT3_0` | 4000 | 收入 +8/s |
| extractorT3 | overclocked | `extractorT3_overclocked_0` | 8000 | 收入更高、血量更低，可撤销 |
| extractorT3 | reinforced | `extractorT3_reinforced_1` | 3000（action 字段；总价 6100→10100） | 更多血、护盾、自修，可撤销 |
| fabricatorT1 | fabricatorT2 | `fabricatorT2_0` | 4400 | |
| fabricatorT2 | fabricatorT3 | `fabricatorT3_0` | 7500 | |
| outpostT1 | outpostT2 | `outpostT2_0` | 2000 | 更大视野 |
| laserDefence | 升级 | `102`（隐藏） | 2000 | 更长射程/更快充能/更多血 |
| repairbay | — | — | — | 无升级；维修动作 `c_2`/`c_3` |
| experimentalLandFactory | — | — | — | 无升级；直接造实验单位 |

### 2.2 炮塔（地面 / 防空）

| 建筑 | 升级到 | 动作 id（实测） | 成本 | 备注 |
|---|---|---|---|---|
| c_turret_t1 | c_turret_t2_gun | `c_turret_t2_gun_0` | +1000（总 1500） | |
| c_turret_t1 | c_turret_t1_artillery | `c_turret_t1_artillery_1` | +1600（总 2100） | 超远射程 |
| c_turret_t1 | c_turret_t2_flame | `c_turret_t2_flame_2` | +700（总 1200） | 近距溅射、自修 |
| c_turret_t1 | c_turret_t1_lightning | `c_turret_t1_lightning_3` | +2200（总 2700） | 克护盾 |
| c_turret_t2_gun | c_turret_t3_gun | `c_turret_t3_gun_0` | +11000（总 12500） | |
| c_turret_t1_artillery | c_turret_t2_artillery | `c_turret_t2_artillery_0` | +9000（总 11100） | |
| c_turret_t1_lightning | c_turret_t2_lightning | `c_turret_t2_lightning_0` | +8000（总 10700） | |
| c_antiAirTurret | c_antiAirTurretT2 | `c_antiAirTurretT2_0` | +1200（总 1800） | |
| c_antiAirTurret | antiAirTurretFlak | `antiAirTurretFlak_1` | +4000（总 4600） | 短程、溅射、大血量 |
| c_antiAirTurretT2 | c_antiAirTurretT3 | `c_antiAirTurretT3_0` | +11000（总 12800） | 长射程 |
| mechBunker | mechBunkerDeployed | `mechBunkerDeployed_0` | 0 | 展开：加射程 + 护盾 |

### 2.3 编译内置的隐藏动作

以下动作在录像里能观测到可用，但 agent 序列化时因为 `target_type == null` 被丢弃，所以 `rl/game_catalog.json` 的 `observed_actions` 里看不到，只能从反编译枚举确认：

| 建筑 | 动作 | id | 成本 |
|---|---|---|---|
| landFactory | landFactory (tech 2) | `110` | 2000 |
| airFactory | airFactory (tech 2) | `110` | 1500 |
| seaFactory | seaFactory (tech 2) | `110` | 2000 |
| laserDefence | laserDefence (upgraded) | `102` | 2000 |

## 3. 生产目录（录像实测）

ini 的 `builtFrom_*` 对 classic 阵营不全（编译内置单位没有 ini），所以下表来自 182 场录像里各工厂实际出现的 `u_*` 动作。“T1/T2”按动作在所有帧里是否始终可用划分：升级前只有 T1 一批，升级后才出现 T2 一批。

- **commandCenter**：T1 builder、scout
- **landFactory**：T1 builder、scout、c_tank、hoverTank、c_artillery；升级后 hovercraft、missileTank、plasmaTank、heavyTank、combatEngineer、heavyArtillery、heavyHoverTank、c_laserTank、c_mammothTank（另动作：110）
- **airFactory**：T1 lightGunship、c_interceptor、c_helicopter；升级后 spyDrone、dropship、gunShip、heavyInterceptor、amphibiousJet、aaBeamGunship、bomber、missileAirship（另动作：110）
- **seaFactory**：T1 builderShip、gunBoat、lightSub、missileShip、hovercraft、battleShip、attackSubmarine；升级后 heavyAAShip、heavyBattleship、heavyMissileShip、heavySub、nautilusSubmarine、experiementalCarrier（另动作：110）
- **mechFactory**：T1 builder、mechGun、mechMissile、mechArtillery、mechBunker（另动作：mechFactoryT2_2）
- **mechFactoryT2**：T1 builder、mechGun、mechMissile、mechEngineer、mechArtillery、mechBunker、mechMinigun、mechLaser、mechLightning、mechHeavyMissile、mechFlame
- **experimentalLandFactory**：T1 combatEngineer、fireBee、c_experimentalTank、nautilusSubmarineLand、experimentalHoverTank、experimentalDropship、experimentalSpider

## 4. 单位价格速查

| 单位 | 价格 | HP | 科技 | 移动 | 来源 |
|---|---|---|---|---|---|
| c_tank | 350.0 | 210.0 | 1.0 | LAND | ini |
| hoverTank | 450 | None | None |  | 编译 |
| c_artillery | 900.0 | 140.0 | 1.0 | LAND | ini |
| scout | 700.0 | 350.0 | 1.0 | HOVER | ini |
| c_helicopter | 700.0 | 150.0 | 1.0 | AIR | ini |
| c_interceptor | 600.0 | 250.0 | 1.0 | AIR | ini |
| c_laserTank | 1600.0 | 400.0 | 2.0 | LAND | ini |
| heavyTank | 800 | None | None |  | 编译 |
| heavyHoverTank | 1000 | None | None |  | 编译 |
| hovercraft | 600 | None | None |  | 编译 |
| c_mammothTank | 3900.0 | 2600.0 | 2.0 | LAND | ini |
| missileTank | 2500.0 | 1100.0 | 2.0 | LAND | ini |
| plasmaTank | 1000.0 | 220.0 | 2.0 | LAND | ini |
| heavyArtillery | 3100.0 | 600.0 | 2.0 | LAND | ini |
| combatEngineer | 3500.0 | 1000.0 | 2.0 | HOVER | ini |
| mechGun | 600.0 | 500.0 | 1.0 |  | ini |
| mechMissile | 900.0 | 500.0 | 1.0 |  | ini |
| mechArtillery | 1400.0 | 500.0 | 1.0 |  | ini |
| mechBunker | 4500.0 | 800.0 | 1.0 | OVER_CLIFF | ini |
| mechEngineer | 5000.0 | 2000.0 | 2.0 | OVER_CLIFF | ini |
| mechFlame | 12000.0 | 4500.0 | 2.0 |  | ini |
| mechLaser | 7000.0 | 1200.0 | 2.0 |  | ini |
| mechLightning | 5200.0 | 2000.0 | 2.0 |  | ini |
| mechMinigun | 5000.0 | 600.0 | 2.0 |  | ini |
| mechHeavyMissile | 8500.0 | 2500.0 | 2.0 | OVER_CLIFF | ini |
| bomber | 4000.0 | 3000.0 | 2.0 | AIR | ini |
| gunShip | 800 | None | None |  | 编译 |
| lightGunship | 250.0 | 50.0 | 1.0 | AIR | ini |
| aaBeamGunship | 6000.0 | 2500.0 | 2.0 | AIR | ini |
| spyDrone | 1500.0 | 1500.0 | 2.0 | AIR | ini |
| dropship | 800 | None | None |  | 编译 |
| missileAirship | 3900.0 | 1000.0 | 2.0 | AIR | ini |
| heavyInterceptor | 1200.0 | 150.0 | 2.0 | AIR | ini |
| amphibiousJet | 2000 | None | None |  | 编译 |
| c_experimentalTank | 14000.0 | 6000.0 | 2.0 | LAND | ini |
| experimentalHoverTank | 21000 | None | None |  | 编译 |
| experimentalSpider | 70000.0 | 10000.0 | 1.0 | OVER_CLIFF_WATER | ini |
| fireBee | 12000.0 | 4900.0 | 1.0 | AIR | ini |
| experimentalDropship | 30000.0 | 8000.0 | 1.0 | AIR | ini |
| gunBoat | 300 | None | None |  | 编译 |
| battleShip | 1500 | None | None |  | 编译 |
| attackSubmarine | 800 | None | None |  | 编译 |
| heavyBattleship | 6000.0 | 4000.0 | 2.0 | WATER | ini |
| heavySub | 5500.0 | 1000.0 | 2.0 | WATER | ini |
| heavyAAShip | 3500.0 | 1800.0 | 2.0 | WATER | ini |
| heavyMissileShip | 18000.0 | 3000.0 | 2.0 | WATER | ini |
| nautilusSubmarine | 18000.0 | 4000.0 | 2.0 | WATER | ini |
| builder | 500 | None | None |  | 编译 |
| builderShip | 500 | None | None |  | 编译 |
| extractorT1 | 700.0 | 800.0 | 1.0 |  | ini |

编译内置的关键建筑：landFactory 700、airFactory 1000、seaFactory 1000、commandCenter 3000、turret 500、antiAirTurret 600、builder 500、repairbay 1500、experimentalLandFactory 11000、laserDefence 1200。

## 5. 教师 AI 的建造权重（ini `[ai]`）

| 单位 | buildPriority | noneInBase | noneGlobal | maxEachBase | maxGlobal |
|---|---|---|---|---|---|
| c_antiAirTurret | 0.22 | 0.17 | None | 3.0 | None |
| c_turret_t3_gun | 0.22 | 0.17 | None | 3.0 | None |
| antiAirTurretFlak | 0.2 | 0.15 | None | 5.0 | None |
| c_antiAirTurretT2 | 0.2 | 0.15 | None | 5.0 | None |
| c_antiAirTurretT3 | 0.2 | 0.15 | None | 5.0 | None |
| fabricatorT1 | 0.03 | 0.04 | 0.1 | 1.0 | 5.0 |
| mechFactory | 0.03 | 0.04 | 0.1 | 1.0 | 5.0 |
| antiNukeLauncherC | 0.01 | 0.04 | 0.1 | 1.0 | 2.0 |
| nukeLauncherC | 0.01 | 0.04 | 0.1 | 0.0 | None |
| laboratory | 0.0 | None | None | None | None |

只有 10 个 ini 单位带 `[ai]`；c_tank/heavyTank 等 classic 单位的权重写在内置 AI 代码里。决策代码在反编译树 `com/corrodinggames/rts/game/b/`（`b.java` 1523 行、`c.java` 902 行、`e.java` 517 行等）。

## 6. 机器人当前覆盖与差距

当前 econ 动作 17 类（0 none、1 extractor、2 factory、3 turret、4 up_extractor、5 up_factory、6 up_turret、7 air_factory、8 mech_factory、9 repair_bay、10 fabricator、11 command_center、12 outpost、13 aa_turret、14 laser_defence、15 experimental_factory、16 up_fabricator）。

| 缺口 | 现状 | 影响 |
|---|---|---|
| 陆/空/海厂 T2 | 动作 id `110` 被 agent 丢弃，pilot `upgrade` 只按 target_type 找 | 永远出不了 T2 陆军/空军；这是 1v1 后期打不过的核心之一 |
| 激光防御升级 | 动作 id `102` 同样被丢弃 | 1200 → 2000 的升级用不了 |
| 炮塔炮种 | `up_turret` 只按 target 分类选最低级升级，无法表达火炮/火焰/闪电/Flak | 模型没有炮种概念；实际只升过 AA T2 52 次 |
| 防空 T3 / Flak | 动作存在但动作空间没有对应类 | 对空只到 T2 |
| 前哨/制造机/修理湾升级 | 有动作，无映射或成本 | 未用 |
| 动作成本 | agent 不暴露 cost；mapping 里只有采集器成本表 | 升级决策靠硬编码，工厂/T2 成本未知 |

## 7. 建议的实施顺序

1. **agent**：`actionDetails` 保留 `target_type == null` 的动作，并反射动作的 `c()` 方法增加 `cost` 字段。
2. **pilot_api**：`upgrade` 支持按 `action` id 直接升级（target_type 可为空）；观察里带上 cost。
3. **action_mapping**：`up_factory` 对 landFactory/airFactory/seaFactory/mechFactory 统一发升级（`110` 或 `mechFactoryT2_2`），用真实 cost 替代硬编码；`up_turret` 增加炮种选择（至少 gun T2、AA T2、Flak）。
4. **动作空间**：若要模型自己学会选择炮种/工厂升级，需要扩展 econ 类并重训（从 r13 继续、旧数据不丢、留出集不改善则回滚）。
5. **真机验证**：重开游戏 + 新构建 agent，观察一次陆厂升 T2 并产出 T2 单位；记录回执与录像。

## 8. 复现

```
# 反编译
java -jar C:/Users/Qweque/rwtools/cfr.jar "D:/SteamLibrary/steamapps/common/Rusted Warfare/game-lib.jar" --outputdir C:/Users/Qweque/game-scan/src --silent true
# 生成机器可读目录（读取 ini + 翻译 + 录像）
python C:/Users/Qweque/game-scan/gen_catalog.py
```

完整单位/动作/升级数据见 `rl/game_catalog.json`；工厂动作明细在其 `owner_actions` 字段，升级成本在其 `builtin_upgrades` 字段。