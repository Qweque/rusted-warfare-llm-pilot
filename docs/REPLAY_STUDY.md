# 真人录像研究（Kingdoms 10p，2026-11-26 23:21）

录像：`Kingdoms (10p) [by Vulkan] [v1.15] (26 十一月 2026 23.21.07).replay`
（29.7 分钟，8015 条命令，7 名真人、3 个空位/AI）。

解析器：`rl/replay_data.py`；报告：`python -m tools.study_replays --replay "<path>"`。

## 解码格式

录像尾部是长度前缀块流：`writeUTF(name) + int32(length) + payload`。
`rc` 块 = `int32 frame` + `"c"` 块；`c` 块第一条字节是**玩家/队伍 id**，
之后按 `com.corrodinggames.rts.gameFramework.e.a(as)` 的顺序编码：生产/建造单
（含建筑类型与世界坐标）、目标点、被选单位 id 列表、动作 id 字符串
（`"-1"` 表示纯移动点击）。chat 块给出玩家名与断线/desync 信息。

## 各玩家的打法（按经济强度排序）

| 玩家 | 经济升级 | 出兵 | 备注 |
| --- | --- | --- | --- |
| team 4 | 182（36 次 T2、32 次 T3、26 次 T3_reinforced） | 521（hover tank、scout、gunship、helicopter、interceptor） | 29:40 仍在操作，全场最强 |
| team 5 | 14 | 491（amphibiousJet 347、missileAirship 71、aaBeamGunship） | 纯空军海，最后 5 分钟 303 次出兵 |
| team 8 | 14 | 48 | 经济早但产能低 |
| team 9 | 8 | 528（lightGunship、heavyHoverTank、battleShip、interceptor） | 海空混编 |
| team 3 | 5 | 153（laserTank、missileTank、mechLightning） | 纯地面机甲 |
| team 1 | 1 | 106 | 12 个 builder 抢建 |
| team 7 | 0 | 103 | 开局堆 8 个防空塔，后期 amphibiousJet |

## 可复用的时间点（team 4，最像胜者）

- 0:04 侦察兵；0:14 第一个采集器；**0:36 采集器升 T2；0:59 第二个采集器；
  1:09 第一个升 T3**；1:26 第二个升 T2；1:45 出第一台 hover tank。
- 3:10 前后拿下第 3、4 个矿点，并开始 T3_reinforced/overclocked 循环升级。
- 全程持续补侦察（35 次）与混合兵种，20 分钟后仍有 100 次/5 分钟的出兵。

## 同一张地图的 2v2（Dire Straight 2p，2026-11-28 20:57）

`Dire Straight (2p) [by uber] ... 20.57.21.replay`（22 分钟，team 0/1，起始资金 4000）：

- team 1：0:04 采集器 → **0:28 升 T2** → 1:08/1:10 同时补第 2、3 个采集器 →
  1:42/1:54 再升 T2 → **2:33~2:51 连下 5 座炮塔** → 3:51/3:55 升 T3 →
  5:49 升 T3 overclocked。全程只有 3 个采集器（不是 6 个），靠升级提高产量。
- team 0：0:45 先防空塔 → 侦察兵连出 → 2:09 才造第一个采集器，
  2:54/4:00 升 T2/T3，4:06 起转空军（gunship/helicopter/interceptor）。

结论：在这张图上，**先升级已有的 1~2 个采集器，再补第 3 个，再考虑炮塔**，
和 10 人录像一致；我们的宏已按这个顺序（0:10 左右 T2，150 秒前抢第 3 点，
之后才补塔和工厂）。

## 对机器人（`swarm`）的直接影响

1. **升级要早**：以前等 1800 闲置资金才升级，真人 0:36 就 T2、1:09 就 T3。
   现在宏在“下一级升级费用足够”时立即选 econ=4（T2 $1400，T3 $4000），
   并且升级指令带资金闸门，避免发出买不起的点击。
2. **空军**：真人几乎人人有空军。现在 3 个地面工厂后建 1 个 `airFactory`（econ=7），
   并在有空中工厂时用 army=5 同一次决策同时训练空军和地面（不是只造坦克）。
3. **侦察**：前 90 秒先出 1 个侦察兵（army=6），真人开局都会出 2-5 个。
4. **第三个矿点**：只在 150 秒前尝试；之后 AI 已占，继续派 builder 只会送死
   （1v1za 从 190 秒到 440 秒每 20 秒死一个 builder）。
5. **悬空工地**：已下达但尚未出现的工地按“已占用”处理，避免 12 秒后又点同一个矿点。

## 行为克隆的现状（2026-11-29，未解决）

`python -m rl.real_bc` 能跑通（human 40 epoch + campaign 120 epoch，econ/army 准确率
0.67），但产出的 `rl/runs/real_bc/pretrained.pt` **塌缩成常数策略**：在真人录像的
每个快照上都是 `econ=factory`(98.6%) / `army=attack`(99.9%)，采样也一样。这样的策略
不能上真机（每拍都进攻、不造采集器）。

原因（已核实）：

- 标签来自“下一拍玩家下达了什么命令”：真人录像 econ 183/211、army 183/211 是 none，
  只有 26 次 attack；campaign 录像（内置 AI 在打）army=attack 688/774。
- `_class_weights` 把多数类 none 压到 0.05、少数类抬到 10，加权损失的最优解就是
  “永远预测某个少数类”，于是塌缩成 factory/attack。
- campaign 阶段（120 epoch）在 human 阶段（40 epoch）之后，用 AI 数据覆盖了真人先验。

要修的方向（下一步，改动较大）：

1. 标签改成“当前意图”而不是“下一拍命令差”（例如：有闲置 builder 且矿点未满 →
   extractor；工厂空闲且资金够 → train），否则 none 类无法和状态对应。
2. 丢掉 none 类，或至少不要把 none 的权重压到 1 以下；human 数据放在最后一个阶段。
3. 训练后必须检查 argmax/采样分布不是常数，再考虑上真机。

当前真机仍用脚本宏 `--scripted swarm`；它在本目录的 `docs/MATCH_LOG.md` 里持续迭代。
