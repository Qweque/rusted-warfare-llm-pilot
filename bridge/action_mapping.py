"""Translate macro ``(econ, army)`` decisions into concrete bridge commands.

The policy in :mod:`rl.sim` emits two small integers every two seconds::

    econ  0 nothing
          1 build extractor   2 build factory      3 build turret
          4 upgrade extractor 5 upgrade factory    6 upgrade turret
    army  0 nothing
          1 train tank        2 train artillery    3 attack          4 defend

:func:`plan_actions` is a pure function.  It only reads the typed
:class:`~bridge.rts.observations.Observation` plus the agent ``map`` message and
returns JSON-serialisable command dictionaries in the order

    build / upgrade / train  ->  delegate  ->  move

Action ids, target types and footprints are always taken from the observed
``UnitObservation.action_details``; nothing is hard-coded.  Building/unit
classes reuse :func:`rl.real_bc.classify_building` /
:func:`rl.real_bc.classify_unit` (read-only import).

Coordinates
-----------
For ``build`` commands ``x``/``y`` are the **top-left cell of the building
footprint**.  That is what the command channel consumes: ``GameCommands.build``
derives the anchor as ``grid - offset`` and ``work_orders`` treats ``target`` as
the occupied top-left cell.  Extractor placement uses the resource cell
verbatim, which is identical for the usual 1x1 extractor.  When checking
whether an *existing* building occupies a cell its footprint is interpreted as
``origin = point + (ox, oy)``, matching the snapshot and work-order code.

If no legal site, builder, factory, upgrade target or army target exists the
corresponding command is simply omitted.  Any unexpected input shape yields an
empty plan instead of raising, so the decision loop can never be taken down by
one malformed snapshot.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

from bridge import roles
from rl import unit_stats
from rl.real_bc import PRODUCE_NAMES, classify_building, classify_unit

# econ id -> classified building base.  ``airfactory`` is its own base so the
# macro can ask for air production explicitly; the classifier still counts it
# as a factory for income/featurisation purposes.
_BUILD_ACTIONS = {1: "extractor", 2: "factory", 3: "turret",
                  7: "airfactory", 8: "mechfactory", 9: "repairbay",
                  10: "fabricator", 11: "commandcenter", 12: "outpost",
                  13: "aaturret", 14: "laserdefence",
                  15: "experimental"}

# Repair bay has no ini definition; this keeps old recordings executable.
_DEFAULT_FOOTPRINT = {"repairbay": {"w": 3, "h": 3, "ox": -1, "oy": -1}}

# Upgrade price list for the only tiers measured on the real map.  Without a
# gate the macro asked for a 4000-credit T3 upgrade while holding 1500 and the
# click was refused, then it asked again ten seconds later.  Humans in the
# 10-player replay reach T2 at 0:36 and T3 at 1:09, so the credits are there
# early; the gate only stops impossible requests.
_UPGRADE_COSTS = {("extractor", 2): 1400, ("extractor", 3): 4000}

# 1v1zr/1v1zt: factories spend every credit the moment it arrives, so the
# extractor count sat at 3 and the income never grew.  Measured in the live
# 1v1: funds hovered at ~300 with econ=4 decided 22 times and never clicked.
# Real players bank early; from 25% of the price the planner stops buying
# units until the upgrade lands (a T2 pays back in ~350 s at +4 credits/s but
# doubles the late economy; a T3 pays back in ~500 s at +8/s).
_UPGRADE_RESERVE = 0.25
# 用户战略（2026-12-01）：升级要算风险账。T2 升级 1400 换 +4/s，回本 350s；
# T3 4000 换 +8/s，回本 500s。离敌人太近的矿升完就被拆，等于把升级钱连同
# 矿一起送掉（show43 中场两矿 t≈200s 被炮击拆掉）。视距内敌人进入这个半径、
# 或离镜像敌方基地过近的矿，一律不升级；没有安全目标就不攒这笔升级钱。
_UPGRADE_DANGER_CELLS = 22.0
_UPGRADE_ENEMY_BASE_CELLS = 45.0
# 用户战略：工厂升级优先于继续产 T1。T2 工厂解锁高级兵种；余额到下限后
# 停 T1 产线攒钱，升级落地后再恢复（高级兵种价值高于一辆坦克）。
_FACTORY_UPGRADE_BANK_FLOOR = 1200.0
# An unaffordable requested structure holds unit production only while it is
# a normal economy item; bigger set pieces would freeze the army for minutes.
_SAVE_FOR_REQUEST_MAX = 1500

# The BC policy alternates intents every 0.5 s decision, so "mech" arrives in
# isolated votes (produce=10 / econ=8 mixed with tank and artillery orders)
# rather than a sustained request.  A per-decision save flag therefore never
# survives long enough to bank the 1000-credit mech factory: in show35-r50
# (match-32) mech was voted at t=211-218, 235-252 and 266-270, funds sawtoothed
# 130 -> 999 -> 324 on the intervening train orders, and the factory was never
# built.  Remember the last mech vote for a short window and bank across the
# decisions in between; the freeze only starts once the bank is already close
# to the price so most of the money accumulates without starving the army.
_MECH_WANT_WINDOW_S = 30.0
_MECH_BANK_FLOOR = 700
# Early game is economy, builders and the first army; a T1 factory that costs
# three tanks is a midgame answer to the AI's T2 hulls.
_MECH_BANK_EARLIEST_S = 100.0
# The first mech hull needs the same treatment once the factory stands.
# Match-34: factory 1488 was complete from t=415, the head voted mech 33 times
# afterwards, and its production queue stayed empty until the defeat at t=624 -
# the land factories are ordered first (lower ids) and the shared budget was
# gone on 350-credit tanks before the mech factory's turn.  A recent mech vote
# now gives the mech factory first claim on the balance, and the last few
# hundred credits are banked so the 600-credit mechGun can land.
_MECH_HULL_FALLBACK_PRICE = 600.0
_MECH_HULL_BANK_MARGIN = 250.0
_MECH_STATE = {"want_s": -1e9, "last_s": -1e9}

# The simulator starts each side with two builders and lets them both work;
# the real game starts with one, so keep a second one in production.  Without
# it the macro policy accumulates credits faster than a lone builder can spend
# them (observed: 2.9k unspent at 114 s while one factory was still 34%).
MIN_BUILDERS = 2
# Used only if an agent build omits the builder action's cost (the real command
# centre reports 500).
_BUILDER_FALLBACK_PRICE = 500

# The simulator starts every side with an extractor (and a factory), so the
# learned policy never had to learn to keep income alive; measured on real
# games it picks "build extractor" for under 2% of decisions and starves at
# 8 credits/s.  The real game starts with only a command centre, so an idle
# builder first restores this small economy floor.
# The real game starts with only a command centre, so an idle
# builder first restores this small economy floor. 用户战略（2026-12-01）：
# 矿位多就继续铺——收入是滚雪球的，6 个矿位只用了 3 个（show45-r60）。
MIN_EXTRACTORS = 2
# 有护卫/塔覆盖时最多铺几座矿。Dire_Straight 只有 6 个矿位，但 Hills/Fire/
# Lake 有 9~20 个；写死 6 会让机器人在 20 矿图只铺 5~6 座，而内置 AI 把
# 19 个矿位全占（income 差 3~7 倍，整局被滚雪球）。改为按地图可达矿位动态
# 定上限，见 ``_extractor_cap``；此值只作下限兜底。
MAX_EXTRACTORS = 6

_UPGRADE_ACTIONS = {4: "extractor", 5: "factory", 6: "turret",
                    16: "fabricator"}

# Placement prices (credits).  Measured from the builder's own build actions in
# a live match (show27-r42, match-24): extractorT1 700, landFactory 700,
# airFactory 1000, mechFactory 1000, c_turret_t1 500, c_antiAirTurret 600,
# laserDefence 1200, repairbay 1500, fabricatorT1 2200, experimental 11000.
# The table used to say landFactory 1000 and airFactory 1200; both are higher
# than the game charges, so ``_build_command`` refused builds the bot could
# actually afford (and ``saving_for_request`` banked past the real price).
# A site ordered while short stands empty until the credits arrive and is then
# blocked as "refused" (airFactory at three different cells next to the
# command centre while the same cells accepted a land factory later).
_BUILD_PRICES = {"extractor": 700, "factory": 700, "airfactory": 1000,
                 "mechfactory": 1000, "seafactory": 1000,
                 "turret": 500, "repairbay": 1500,
                 "fabricator": 2200, "commandcenter": 3000, "outpost": 1500,
                 "aaturret": 600, "laserdefence": 1200,
                 "experimental": 11000}
# Cheap land hull: what an army-less bot must always be able to buy back.
_TANK_PRICE = 350

# An enemy building this close to our command centre is a forward creep, not
# a stray: measured in 1v1u a landFactory 20-30 cells out killed both
# extractors.  Clear it with the home army before it becomes a base.
_CREEP_CELLS = 35.0
_CREEP_MIN_ARMY = 6
# Enemy economy buildings this close to our defence post are worth attacking:
# after the AI takes a contested pool it puts an extractor there, right next
# to the army that was pushed back (observed at 240-300 s in every 1v1).
_POST_RAID_CELLS = 20.0

# Defending units acquire targets inside their own weapon range only, and the
# AI's artillery (290 world units = 14.5 cells) outranges every turret on the
# map.  In 1v1zo two c_artillery sat 18 cells from the home army, shelled the
# home extractor to zero at 313 s and the army never moved: the defence order
# was a fixed point 4 cells away.  When a ground unit is this close to the
# post, walk at it instead of standing still.
_DEFEND_ENGAGE_CELLS = 25.0

# Ground turret reach (165 world units).  Anything that outranges this line is
# never answered by the static defences and must be walked at by the army.
_TURRET_REACH_CELLS = 8.25

# The siege answer (army charges the outranging artillery) is only trusted for
# buildings around the base: the income core and the command centre.  Match-31
# (t=154-175) charged the whole army 45 cells out to an enemy c_artillery that
# was shelling the *forward turret* at (50,49); a helicopter and two gunships
# escorted it, the army had one scout, and it was wiped - the mid pools and
# then the game went with it.  A 500-credit forward turret is not worth the
# army; the home extractor 10 cells from the command centre is.
_SIEGE_HOME_CELLS = 25.0

# Soft caps for ``_fallback_build``.  Measured real economy: two reachable
# pools (~45 credits/s) fund three factories (one tank per ~17 s needs ~21/s);
# more factories cost 1000 each and idle.
_FALLBACK_CAPS = {"factory": 3}

# Hard caps on factories, mirroring what the built-in AI fields in a 1v1
# (2 land + 1 air by 90 s, 4 land at 900 s).  Without a cap the econ head kept
# answering "factory" on a rich, fogged map and built ten land factories while
# the army stayed at zero (Hills, 400 s, 14k credits idle).
# Hard caps on factories.  The built-in AI fields 4 land factories by 900 s;
# 用户战略（2026-12-01）：制造器多、资源用不完时继续补陆/空/机械工厂，
# 所以上限比“够用”略高，由余额分支逐步补到。
_BUILD_CAPS = {"factory": 5, "airfactory": 3, "mechfactory": 3,
               "seafactory": 1}
_FACTORY_NEEDLES = {"factory": "landfactory", "airfactory": "airfactory",
                    "mechfactory": "mechfactory",
                    "seafactory": "seafactory"}
# 工厂升级顺序：陆军先解锁 T2 兵种，其次空军（1500 便宜、解锁制空/运输），
# 最后机械（4000）。但每类先升一座，再回头升同类第二座（见 _upgrade_command）。
_FACTORY_CLASS_PRIORITY = {"factory": 0, "airfactory": 1, "mechfactory": 2,
                           "seafactory": 3}

# The production head answers "none" on states it has never seen (rich fogged
# maps); leaving every factory idle while thousands of credits pile up loses
# the match.  From this many spendable credits the planner keeps the trained
# ground mix producing, unless it is saving for an upgrade or a structure.
_RICH_IDLE_FUNDS = 1200
# 用户战略：工厂升到 T2 后，余额够就先产 laser tank（1600，可对空），
# 不再继续堆 350 的 T1 坦克；预算剩多少再补 T1。
_ADVANCED_HULL_FUNDS = 1200.0
# 用户战略（2026-12-01）：后期就该打高级兵种。这个时间点之后，工厂已 T2
# 时产线只出高级兵（laser/heavy/mech），不再回流 T1 坦克；宁可空厂攒钱。
_ADVANCED_ONLY_S = 600.0
# The scout costs 700 (double a tank) and the policy over-selects it on empty
# maps; only pay for it when air is visible or the bank is comfortable.
_SCOUT_RICH_FUNDS = 1200

# Order kinds that keep a builder busy.  The real game constructs a freshly
# placed site through its *repair* action, so a builder working on a site
# reports ``repair`` rather than ``build``; treating it as idle made the
# planner restart construction elsewhere every ten seconds.
_BUSY_BUILDER_ACTIONS = frozenset({"build", "repair"})

# Terrain cells that cannot host a building.  '=' (bridge) is buildable.
_UNBUILDABLE = frozenset({"~", "^", "#", " "})

# 大 footprint（实验工厂 5x7=35 格）在密集基地里更容易落不下：施工时
# 只要有一个单位站在工地上或找不到贴边的施工位，游戏就静默取消。
_LARGE_FOOTPRINT_CELLS = 20

# How far (in grid cells) to look around the own command centre for a factory
# or turret site.  The scan is cheap; the bound only keeps "nearby" meaningful.
_SEARCH_RADIUS = 24

# A turret is placed this many cells from the command centre toward the
# mirrored enemy base, so it covers the approach (and usually the closest
# extractor) instead of sitting on top of the base.
_TURRET_LEAD_CELLS = 7.0

# A pool beyond the safe radius is still usable when an own turret already
# covers it (turret creep).  Dire_Straight's third pool sits 51 cells out and
# is the contested one: taking it is the only way past a 2-pool income.
_COVERED_EXTRACTOR_CELLS = 60.0
_COVER_CELLS = 9.0
# Only creep when there is an army to escort the builder; otherwise it dies on
# the way (measured: 70-90-cell walks ended the whole game).
_FORWARD_MIN_ARMY = 8
_FORWARD_ESCORT = 4
# A far-pool site (turret beside an outlying extractor) is only ordered while
# an own combat unit is this close to it; otherwise the builder walks alone.
_FAR_SITE_ESCORT_CELLS = 14.0

# An extractor placed far from the base is an unescorted builder walk across
# open ground.  Measured in real games: once the two nearby pools were taken,
# the floor rule sent the only builder to pools 70-90 cells away and it died
# on the way, every time.  55 cells covers the Dire_Straight pools the built-in
# AI takes every match: home (10), mid (39) and the centre pool at 52 cells -
# 45 left that one permanently out of reach while the AI mined it with a T2.
# The per-pool escort gates still apply beyond 30 cells, so this only widens
# the *candidate* set, never an unescorted walk.
_MAX_EXTRACTOR_CELLS = 55.0

# Do not place a new extractor next to a visible enemy unit or building: it
# would be destroyed before it pays for itself.  Also from the same recording:
# a builder walked past an enemy push to build at the far pool.
_ENEMY_BUILD_CLEARANCE = 20.0

# Early game, when income is thin and the half-map is quiet, a pool just past
# the home ring is taken without waiting for a turret to cover it.  The user's
# rule: with few resources and no danger, build more extractors.  show56-r73:
# the 39-cell pool (65,54) is *closer to us than to the AI* (39 vs 55 cells)
# and the AI had it by t~500 in all six matches while our builder only left at
# t=288, after the escort gate opened.  Widen the quiet-window reach to 42 so
# the second builder walks there while the half-map is still empty.
_EARLY_EXTRACTOR_CELLS = 42.0
# 家里第一个环只有 1 个矿池时，42 格会把第二个矿池漏在门外一格：Lake 的
# 次近矿池在 43.0 格、Two_cold_sides 36 格能进但第三个在 39，Fire Bridge
# 的第二个在 54.5 格。开局只有一座矿就是必输局（并行四图 0/10 全是这个
# 死法），所以安静窗口内不足两个可用矿池时，放宽到与远矿上限相同的 55 格。
_EARLY_QUIET_STRETCH_CELLS = 55.0
_EARLY_EXPANSION_UNTIL_S = 240.0
_QUIET_BASE_CELLS = 25.0
# Beyond the safe radius (45) a pool is a walk across open ground; with the
# early-expansion window over, the walk needs an own combat unit this close
# to the pool (match-34 lost both builders on the mid-pool walks).
_EXTRACTOR_ESCORT_CELLS = 30.0
# 用户反馈（2026-12-01）：show49 整局只有 1 座矿，中距矿池（39~43 格）因为
# “14 格内要有己方战斗单位”永远没人去，敌人 31 座建筑打我们 18 座。
# 军队达到这个规模后，远矿不再要求贴身护卫，由机动部队前往护送
# （2 人即可分 1 队；4 人的旧门槛在 100x 下让全图矿池永远选不上）。
_FAR_POOL_ESCORT_ARMY = 2
# 远矿护送分队规模：军队到 4 人即分 2 人跟建造者一起走，不抽空家防。
_FAR_POOL_ESCORT = 2
# 远矿选址放宽：军队 ≥2 且矿池 10 格内没有可见敌军时，不要求军队已经
# 蹲在矿上（show53/54 的死锁：AI 占住中场矿池 → 永远不选远矿 →
# 收入卡在 1 座矿 + 指挥部 13.5/s，被 AI 的 5 座 T2 矿滚雪球）。
_ESCORT_POOL_CLEAR_CELLS = 10.0
# 任何矿 16 格内出现敌军，机动部队无条件去救（远矿不受 22 格家防半径限制）。
_EXTRACTOR_DEFEND_CELLS = 16.0

# 用户战略（2026-12-01）：经济开局优先。先把矿和资源制造器（fabricator）铺起来，
# 用地面炮塔和防空护住，缓出部队；任何阶段都留一部分资金给建筑升级/新建筑/
# 高级兵种，而不是把余额全部变成 350 的坦克。
_ECONOMY_OPENING_UNTIL_S = 240.0
_HOME_THREAT_CELLS = 26.0
_OPENING_GARRISON_MAX = 6
_TREASURY_FRACTION = 0.30
# 攒 fabricator 的余额下限：到了这个数就先不产兵，直到 2200。
# match-39 用了 1400，收入被同时在建的塔/工厂吃掉，整局没到过 2200；
# 700 仍不够——show43 只有一个矿时收入 ~12/s，工厂每 350 就买一辆坦克，
# 余额几乎碰不到 700。降到一辆坦克的价格，让攒钱从第一个波峰开始。
_FABRICATOR_BANK_FLOOR = 350.0
# 用户战略（2026-12-01）：制造器不是“一座就够”。每座 +2 cr/s 且可升级，
# 目标数随时间/矿数增长（见 ``_fabricator_target``），上限留一点余量。
_FABRICATOR_MAX = 5
# 后续制造器的攒钱下限：只在余额已经过千时停手攒，避免低余额长期冻结产兵。
_FABRICATOR_REPEAT_BANK_FLOOR = 1200.0
# 收入升级（采矿器 T3 4000 / 制造器 T2 4400）的攒钱下限：到半价就停手，
# 别再往部队和塔里填。show43 整局余额卡在 ~500，唯一的 T2 矿和 T1 制造器
# 一次都没升级，收入封顶 14/s，被 AI 的 T3 经济碾死。
_INCOME_UPGRADE_BANK_FLOOR = 2500.0
# 用户反馈（2026-12-01）：塔造得太多。前端塔环 1 座（吃紧/中后期 2 座），
# 总地面塔数按矿数收敛：1 + 每矿 1 座，上限 6 座；到顶后只升级/补毁不新造。
# show49 一局造/补了 128 座塔，仍被 92 兵的 AI 逐个拆掉——静态塔只是消耗品，
# 钱要留给经济和机动部队。
_TURRET_GUARDS_PER_POOL = 1
_TURRET_ESCALATE_S = 300.0
_TURRET_CAP_BASE = 1
_TURRET_CAP_MAX = 6
_AA_MIN_TOWERS = 2
_DEFENCE_UPGRADE_FLOOR = 1000.0
# 用户反馈（2026-12-01）：修复湾能治疗，权重放大、可以多造几座。
_REPAIR_BAY_CAP = 3
# 激光防御塔：拦截来袭炮弹（AI 的炮兵/导弹），保护前端塔环和建筑。
# 敌人出现远程火力后建 1~2 座，并把它当普通建筑一样升级（id 102，2000）。
_LASER_DEFENCE_CAP = 2
# 机械工厂 T2（4000）比陆/空工厂贵一截，按“攒大件”处理：余额过这个下限
# 就暂停产兵/补制造器，先把机械厂升上去（用户 2026-12-01 要求）。
_MECH_UPGRADE_BANK_FLOOR = 2600.0

# 实时自适应状态：收入估计 + 每个攒钱目标的持续时长。固定门槛会让某些目标
# 一整局都无法达成（show49：机械厂 T2 的 4000 和制造器目标 5 把产线冻了
# 整局），所以攒钱超过 max_streak 就先放开产兵 cooldown 秒，再继续攒。
_ADAPT: dict[str, Any] = {
    "last_s": 0.0,
    "funds": None,
    "income": 0.0,
    "bank_since": {},
    "hold_until": {},
}

# 正在攒钱/升级的目标工厂：暂不接新的产线订单，队列清空后升级才排得进去。
_TECH_BUSY_FACTORIES: set[int] = set()


def _factory_reserved(unit) -> bool:
    try:
        return int(getattr(unit, "unit_id", -1)) in _TECH_BUSY_FACTORIES
    except (TypeError, ValueError):
        return False


def _adapt_tick(game_s: float, raw_credits: float) -> None:
    """Update the live income estimate; reset on a new match/rewind."""
    last_s = _ADAPT["last_s"]
    last_f = _ADAPT["funds"]
    if game_s + 5.0 < last_s:
        _ADAPT["income"] = 0.0
        _ADAPT["bank_since"].clear()
        _ADAPT["hold_until"].clear()
        last_f = None
    if last_f is not None:
        dt = game_s - last_s
        # 100x 加速后两次决策间隔可达十几游戏秒，放宽窗口与上限（指挥部
        # 13.5/s + 多矿 T3 能到 100+/s），否则样本全被当成异常丢掉。
        if 0.0 < dt <= 30.0:
            delta = raw_credits - last_f
            if 0.0 < delta <= 150.0 * dt:
                _ADAPT["income"] = min(
                    150.0,
                    0.8 * _ADAPT["income"] + 0.2 * delta / dt)
    # 温和衰减：久未采样时估计值缓慢回落，不会永久停在峰值上。
    _ADAPT["income"] *= 0.998
    _ADAPT["last_s"] = game_s
    _ADAPT["funds"] = raw_credits


def _structure_income(own) -> float:
    """按建筑结构估算的毛收入（数值取自游戏 assets/units 的 ini）。

    extractor: T1 8/s、T2 12/s、T3 20/s（超频 30/s）；
    fabricator: T1 2/s、T2 7/s、T3 14/s（游戏说明：比矿慢 4 倍）；
    commandCenter: 实测空场 13.5/s（只有指挥部时连续 140 游戏秒的
    余额斜率），此前完全没算，收入估计长期偏低。
    """
    estimate = 0.0
    for unit in own:
        if not getattr(unit, "building", False):
            continue
        low = str(getattr(unit, "type", "") or "").lower()
        if "commandcenter" in low:
            estimate += 13.5
            continue
        if "extractort3" in low:
            estimate += 30.0 if "overclock" in low else 20.0
        elif "extractort2" in low:
            estimate += 12.0
        elif "extractor" in low:
            estimate += 8.0
        elif "fabricatort3" in low:
            estimate += 14.0
        elif "fabricatort2" in low:
            estimate += 7.0
        elif "fabricator" in low:
            estimate += 2.0
    return estimate


def _income_estimate(own) -> float:
    """毛收入估计：实测值（攒钱窗口采样）与建筑结构估计取大者。"""
    return max(float(_ADAPT.get("income") or 0.0), _structure_income(own))


def _bank_allowed(key: str, game_s: float, active: bool,
                  max_streak: float = 90.0,
                  cooldown: float = 30.0) -> bool:
    """Let a long-saved goal breathe: streak seconds banking, cooldown free."""
    if not active:
        _ADAPT["bank_since"].pop(key, None)
        return True
    if _ADAPT["hold_until"].get(key, -1e9) > game_s:
        return False
    started = _ADAPT["bank_since"].setdefault(key, game_s)
    if game_s - started > max_streak:
        _ADAPT["hold_until"][key] = game_s + cooldown
        _ADAPT["bank_since"].pop(key, None)
        return False
    return True


def _bank_streak(price, raw_credits, income, floor=120.0, cap=300.0,
                 slack=1.25):
    """攒钱窗口要多久才能到价：按实际收入算，低收入的整局目标才可能落地。

    固定 120 秒在 12/s 的收入下只攒 1440，制造器/机甲升级永远差一截，
    30 秒放行又把钱花光（本局真实失败模式）。用缺口/收入估时并留余量。
    """
    try:
        gap = max(0.0, float(price) - float(raw_credits))
        rate = max(1.0, float(income))
    except (TypeError, ValueError):
        return floor
    return min(cap, max(floor, gap / rate * slack))


def _adaptive_army_floor(game_s: float, income: float = 0.0,
                         enemies: int = 0) -> int:
    """兵力底线：随时间和收入上调，封顶 80。

    旧上限 26 让 loss 局整局停在 26 个兵（match-35 inc=54/s，AI 128 个兵
    压家时我方只有 21 个）。收入是产能上限，底线要跟着涨，出现成建制
    敌军时再抬一档。
    """
    try:
        seconds = max(0.0, float(game_s or 0.0))
    except (TypeError, ValueError):
        seconds = 0.0
    floor = 6 + 8 * int(seconds // 600)
    floor += int(max(0.0, float(income or 0.0)) // 10)
    floor += min(30, int(max(0, int(enemies or 0)) * 0.5))
    return min(100, floor)


# --------------------------------------------------------------------- public
def plan_actions(obs, map_data, econ, army, enemy_hint=None,
                 blocked_cells=None, pending_cells=None,
                 pending_buildings=None, funds_reserve=0.0,
                 produce=None, busy_builder_ids=None) -> list[dict[str, Any]]:
    """Return the concrete command plan for one macro decision.

    ``obs`` is an :class:`~bridge.rts.observations.Observation`; ``map_data`` is
    the agent ``map`` message (``width``/``height``/``rows``/``resources``).
    ``econ`` and ``army`` are the policy integers.  ``enemy_hint`` is the last
    place an enemy was seen: when nothing is visible the attack order still
    heads there (the policy's "attack" means "go to the enemy base", which the
    simulator knows but the fogged client does not).  The result is a list of
    JSON-serialisable dictionaries (never raises).  ``blocked_cells`` are map
    cells the game refused to build on before; they are skipped.
    ``pending_buildings`` are the types of sites already submitted and not
    seen yet (the runner's build watches); they stop a second anti-air tower
    being ordered while the first is still under construction.
    ``busy_builder_ids`` are builders already walking to a pending site:
    the observation calls that order ``move``, so they would otherwise look
    idle and the same builder was sent to three sites in two seconds.
    ``produce`` is the real-game policy's separate production decision
    (0 none, 1 tank, 2 artillery, 5 air + ground, 6 scout); ``None`` keeps
    the simulator's behaviour of deriving production from ``army``.
    """
    try:
        return _plan(obs, map_data, econ, army, enemy_hint, blocked_cells,
                     pending_cells, pending_buildings, funds_reserve,
                     produce, busy_builder_ids)
    except Exception:
        # 契约仍然“不抛异常”，但必须把原因留到 stderr：否则空计划会被
        # 误当成策略选择（show46 在 Small_Island 整局 0 动作）。
        import traceback
        traceback.print_exc()
        return []


# ------------------------------------------------------------------ planning
_COMBAT_STATE: dict[str, dict[str, int]] = {"cats": {}}


def _plan(obs, map_data, econ, army, enemy_hint=None,
          blocked_cells=None, pending_cells=None,
          pending_buildings=None, funds_reserve=0.0,
          produce=None, busy_builder_ids=None) -> list[dict[str, Any]]:
    # A featurised {"scalars": ..., "grid": ...} dict carries no unit ids,
    # action ids or positions, so it cannot be turned into concrete commands.
    if not hasattr(obs, "own"):
        return []

    own = tuple(getattr(obs, "own", None) or ())
    enemies = tuple(getattr(obs, "enemies", None) or ())
    # Cells already reserved by a site this bot placed but that has not
    # appeared yet.  Without this the planner re-issued the same extractor
    # click 12 s later (dedupe window is 10 s) and the two builders walked to
    # the same pool while the first site was still under construction.
    reserved = set(blocked_cells or ())
    reserved.update(pending_cells or ())
    econ = _as_int(econ)
    army = _as_int(army)
    air_threat = _air_threat(enemies)
    # 所有生产设施共用本决策的敌方阵容画像（陆军/机械/空军/海军/实验厂）。
    _COMBAT_STATE["cats"] = _enemy_categories(enemies)
    enemy_air = _enemy_air_count(enemies)
    # 1v1zh ordered four anti-air towers in a single second (about 1600
    # credits) because ``_aa_structure_count`` only sees finished buildings;
    # three of them were dead by 270 s.  A pending site counts too.
    pending_kinds = tuple(str(kind) for kind in (pending_buildings or ()))
    # 用户战略：防空塔至少两座（总塔数不设上限），并随后续升级。
    aa_pending = _pending_aa_turret(pending_kinds)
    need_aa_turret = (air_threat
                      and _aa_structure_count(own) < _AA_MIN_TOWERS
                      and not aa_pending)
    # Early, quiet half-map: expand to the contested centre pool without
    # waiting for a turret to cover it (user rule: few resources and no
    # danger -> build more extractors).  The per-site enemy check still applies.
    centre = _own_command_center(own)
    early_quiet = bool(
        centre is not None
        and float(getattr(obs, "game_s", 0.0) or 0.0) < _EARLY_EXPANSION_UNTIL_S
        and not enemies)

    planned: list[dict[str, Any]] = []

    # Saving toward an extractor upgrade: the macro asks for econ=4 before the
    # price is reached, and while the reserve is not complete the army
    # production is paused instead of spending the last credits on another
    # tank (see ``_TECH_BUSY_FACTORIES``).  Only the 1400-credit tier is banked;
    # a T3 at 4000 would freeze production for over a minute.
    # ``funds_reserve`` is money already committed to a build site that is
    # still standing empty (the runner holds it for the in-flight build).
    raw_credits = float(getattr(obs, "funds", 0.0) or 0.0)
    credits = raw_credits - max(0.0, float(funds_reserve or 0.0))
    # Mech-factory want memory, see ``_MECH_WANT_WINDOW_S``.  The state is
    # module-wide; a game_s that jumps backwards means a new match or a replay
    # rewind, so the window is cleared then.
    game_s = float(getattr(obs, "game_s", 0.0) or 0.0)
    _adapt_tick(game_s, raw_credits)
    if game_s + 5.0 < _MECH_STATE["last_s"]:
        _MECH_STATE["want_s"] = -1e9
    _MECH_STATE["last_s"] = game_s
    # 用户战略：经济开局。矿旁地面塔 + 防空没成型、家门口也没有敌人时，先攒钱
    # 铺经济、放缓产兵；敌人进入家门口半径则立即恢复产兵自保。
    home_threat = bool(centre is not None and any(
        (float(u.point.x) - centre.point.x) ** 2
        + (float(u.point.y) - centre.point.y) ** 2
        <= _HOME_THREAT_CELLS ** 2
        for u in _combat_units(enemies)
        if getattr(u, "point", None) is not None))
    _def_world = _read_map(map_data)
    _set_map_rows(map_data)
    # 多路敌军：挑一路推进，其余方向交给塔线防御；挑哪路由在线权重决定。
    _FRONT_STATE["units"] = tuple(_learned_front(own, enemies) or ())
    defence_ready = bool(
        _extractor_count(own) > 0
        and not _front_ground_turret_missing(own, enemies, _def_world,
                                             pending_kinds)
        and (not air_threat or _aa_structure_count(own) > 0 or aa_pending))
    # 政策反复要塔时只在确实缺防的位置放：靠敌方一侧的前端塔环还没补齐，或者
    # 远处有矿且部队就在旁边（塔要跟部队走，不是有空闲就铺塔）。show43 里
    # 政策投了 608 次防空塔 + 425 次地面塔，家里叠到 12 座，收入却被压在
    # 14/s——塔多到没有意义时由这里决定不再造。
    far_def = _uncovered_extractor(centre, own) if centre is not None else None
    forward_def = None
    # 每个决策都更新清剿/视野状态（不能只在 army==3 分支里更新，否则残局
    # 政策改投 0/4 时“20 秒没见敌方建筑”的计时永远不成立）。
    _note_cleanup_seen(enemies, own)
    # 敌方躲进迷雾时按记忆的阵容反制（见 ``_ENEMY_MEMORY``）。
    _COMBAT_STATE["cats"] = _note_enemy_composition(enemies, game_s)
    if centre is not None and _def_world is not None:
        forward_def = _forward_pool(centre, _def_world[3], _def_world[0],
                                    _def_world[1], own, enemies, reserved)
    defence_requested = bool(
        centre is not None
        and (_defence_ring_missing(
                 own, enemies, _def_world, pending_kinds,
                 escalate=home_threat or game_s >= _TURRET_ESCALATE_S)
             or (_ground_turret_count(own) < _ground_turret_cap(own)
                 and far_def is not None
                 and _combat_near(far_def, own, _FAR_SITE_ESCORT_CELLS))
             or (_ground_turret_count(own) < _ground_turret_cap(own)
                 and forward_def is not None
                 and len(_combat_units(own)) >= _FORWARD_MIN_ARMY
                 and _combat_near_cell(forward_def[0], forward_def[1], own,
                                       _FAR_SITE_ESCORT_CELLS))))
    # 用户战略：资源制造器要能真正落地。防线就位、制造器还缺时，为它攒的钱
    # 不得被政策点的建筑花掉——match-39 的 2200 被塔/工厂请求反复截胡，
    # 整局没建成，收入封顶在 2 座 T2 矿。门口真有敌人时才放行防御类请求。
    # 第二座矿常常建不了（唯一近矿若被拆、其余矿在安全半径外需要护卫），
    # 不能因此永远不铺制造器：只要还有 1 座矿在产就继续攒。
    fabricator_bank_active = bool(
        (_fabricator_missing(own, pending_kinds)
         or _fabricator_count(own) < _fabricator_target(own, game_s))
        and defence_ready
        and _extractor_count(own) >= 1
        and raw_credits < _BUILD_PRICES["fabricator"]
        and _bank_allowed(
            "fabricator", game_s, True,
            max_streak=_bank_streak(_BUILD_PRICES["fabricator"],
                                    raw_credits, _income_estimate(own),
                                    floor=120.0, cap=300.0)))
    # 用户战略：矿位铺满后收入只能靠升级（采矿器 T3 20/s、制造器 T2 7/s）。
    # 防线就位、制造器已落地时，把下一个收入升级当作明确的经济目标：余额
    # 到了半价就暂停造塔/产兵攒钱，够了直接升级，不再等政策偶尔投一票。
    income_upgrade = None
    income_upgrade_cost = None
    if (_extractor_count(own) >= 1
            and defence_ready
            and game_s >= _ECONOMY_OPENING_UNTIL_S):
        # 采矿器升级等矿位铺满再谈；制造器升级（T2 7/s）不依赖矿位——
        # 用户反馈（2026-12-01）：制造器一直 T1、从没升级过。铺到 2 座后
        # 就可以攒 4400 升级；show49 攒到 2 座后目标被抬到 min(3,target)，
        # 永远在等下一座，整局没升级过。
        bases = []
        # 收益排序（实测回本时间）：新矿位 700/8/s≈87s ＞ 矿升级 T2
        # 1400/+4/s≈350s ＞ 矿 T3 4000/+8/s≈500s ＞ 制造器 T2
        # 4400/+5/s≈880s ＞ 制造器 T1 2200/2/s≈1100s。矿位还空着就
        # 先铺矿，铺满后再升级矿；制造器有一座就开始考虑升级，不再等
        # 第二座（旧条件 min(2,target) 让升级整局排队）。
        if not free_extractor_sites(obs, map_data, blocked_cells=reserved):
            bases.append("extractor")
        if _fabricator_count(own) >= 1:
            bases.append("fabricator")
        for base in bases:
            skip = (lambda unit, _base=base:
                    _upgrade_risk(unit, _base, own, enemies, map_data))
            cost = _upgrade_cost(base, own, skip=skip)
            if cost is None:
                continue
            candidate = _upgrade_command(base, own, credits=None, skip=skip)
            if candidate is None:
                continue
            if income_upgrade_cost is None or cost < income_upgrade_cost:
                income_upgrade = candidate
                income_upgrade_cost = cost
    mech_missing = bool(
        _factory_count(own, "mechfactory") == 0
        and not any("mechfactory" in str(kind).lower()
                    for kind in pending_kinds))
    mech_factory_ready = bool(
        _factory_count(own, "mechfactory") > 0
        and not any("mechfactory" in str(kind).lower()
                    for kind in pending_kinds))
    # 收入骨架（≥14/s：两座 T1 矿、一座 T2 矿+制造器，或更多）没起来前，
    # 不再加产能建筑：一座矿养 4 座工厂只会全排队等钱，还把矿/制造器的
    # 攒钱打断（本局 1 矿 vs 对方 5 矿、4 工厂只出 18 兵）。
    income_healthy = _income_estimate(own) >= 14.0
    # Record the vote whether or not the factory exists yet: the same 30 s
    # memory banks the factory (below) and the first hull (``mech_hull_wanted``).
    if ((_as_int(econ) == 8 or _as_int(produce) == 10)
            and game_s >= _MECH_BANK_EARLIEST_S):
        _MECH_STATE["want_s"] = game_s
    recent_mech_vote = bool(
        game_s >= _MECH_BANK_EARLIEST_S
        and game_s - _MECH_STATE["want_s"] <= _MECH_WANT_WINDOW_S)
    mech_wanted = bool(mech_missing and recent_mech_vote)
    mech_hull_wanted = bool(mech_factory_ready and recent_mech_vote)
    mech_hull_price = (_mech_unit_price(own, air_threat=air_threat,
                                        enemy_air=enemy_air)
                       if mech_hull_wanted else None)
    upgrade_cost = None
    if econ in _UPGRADE_ACTIONS:
        _eco_upgrade_base = _UPGRADE_ACTIONS[econ]
        # 政策投的采矿器/制造器升级同样要过风险关：政策不认战场态势。
        upgrade_cost = _upgrade_cost(
            _eco_upgrade_base, own,
            skip=(lambda unit, _base=_eco_upgrade_base:
                  _upgrade_risk(unit, _base, own, enemies, map_data))
            if _eco_upgrade_base in ("extractor", "fabricator") else None)
    # A saturated map is the income ceiling: every pool inside the extractor
    # radius is taken, all extractors are T1, and the policy almost never picks
    # econ=4 (4% of decisions in show10-r25, median funds there 414 against the
    # 1400 price).  Income therefore stayed at ~10/s while the built-in AI ran
    # T3 extractors and out-produced us 5:1.  When nothing more can be placed,
    # bank toward the T2 upgrade on the lowest-id extractor regardless of the
    # policy choice - this is what real players and the AI do once the map is
    # full.  Only the T2 tier is forced; T3 stays policy-driven.
    # Only an *income* intent (econ 0/1) should be redirected to the T2
    # upgrade when the map is full.  The old "any non-upgrade econ" test let
    # this fire on an explicit structure request: econ=7 (airfactory) at 900
    # funds set upgrade_cost=1400, so ``banking`` went true and suppressed
    # ``saving_for_request`` for the 1200 air factory, while the 1400 upgrade
    # itself spent the bank the moment it crossed the line (show16-r31:
    # airfactory chosen ~97x, never built, an extractorT2 upgrade re-issued
    # every decision instead).  A structure request must be allowed to bank
    # for its own price.
    saturated_upgrade = None
    _sat_skip = (lambda unit: _upgrade_risk(unit, "extractor", own,
                                           enemies, map_data))
    if (econ in (0, 1)
            and _extractor_count(own) >= MIN_EXTRACTORS
            and not free_extractor_sites(obs, map_data, blocked_cells=reserved)):
        saturated_upgrade = _upgrade_command("extractor", own, credits=None,
                                             skip=_sat_skip)
        if saturated_upgrade is not None and saturated_upgrade.get("building") != "extractorT2":
            saturated_upgrade = None  # only bank/place the first tier here
    if saturated_upgrade is not None:
        upgrade_cost = _upgrade_cost("extractor", own, skip=_sat_skip)
    # 用户战略：制造器还缺时不为采矿器 T3 攒 4000——那会把 2200 的制造器
    # 一直挡在后面（match-2 整整 1528s 没铺出制造器）。先铺制造器，T3 之后再说。
    if (upgrade_cost is not None and econ in _UPGRADE_ACTIONS
            and _UPGRADE_ACTIONS[econ] == "extractor"
            and _fabricator_missing(own, pending_kinds)):
        preview = _upgrade_command("extractor", own, credits=None,
                                   skip=_sat_skip)
        if preview is not None and "t3" in str(preview.get("building", "")).lower():
            upgrade_cost = None
    # Any priced upgrade (T2 1400 and T3 4000) is worth saving for; the old
    # literal 1400 meant a T3 was never banked and never landed.
    # Banking is judged on the raw balance, not the reserve-adjusted one: a
    # pending build site holds its price out of ``credits``, which made the bot
    # think it was poor at 758 raw funds (show12-r27 t=128) and train two tanks
    # down to 101, so the T2 it was saving for never landed.  The reserve is an
    # accounting fiction for in-flight builds; it must not veto the upgrade the
    # economy is trying to reach (same class as the extractor floor).
    banking = bool(
        upgrade_cost is not None and upgrade_cost > 0
        and _UPGRADE_RESERVE * upgrade_cost <= raw_credits < upgrade_cost
        and _bank_allowed("policy_upgrade", game_s, True, max_streak=90.0))
    # 收入升级的攒钱期：只在差最后 20% 时停手冲刺，不再从下限一路冻结——
    # fabricatorT3 7500 让 show45 在 6200 资金下停训 40 分钟（见下 economy_investing）。
    eco_bank_active = bool(
        income_upgrade is not None and income_upgrade_cost is not None
        and max(_INCOME_UPGRADE_BANK_FLOOR,
                0.8 * income_upgrade_cost) <= raw_credits < income_upgrade_cost
        # 门口有骚扰且兵力 ≥4 时也照攒：show56-r73 的 home_threat 从 t≈500
        # 起常真，T3（4000）永远冻不上；4 个兵 + 塔阵足够顶住零散骚扰。
        and _combat_units(own)
        and (not home_threat or len(_combat_units(own)) >= 4))
    # 攒够了先让升级落地，别让同一条决策里的塔/工厂把 4000 花掉。
    eco_upgrade_ready = bool(
        income_upgrade is not None and income_upgrade_cost is not None
        and raw_credits >= income_upgrade_cost)
    eco_hold = eco_bank_active or eco_upgrade_ready

    # Set inside the build branch; also read by ``saving_for_request`` below,
    # so it must exist on every path (an undefined name would raise inside
    # ``_plan`` and ``plan_actions`` would silently return an empty plan).
    banking_for_extractor = False
    # 机械工厂 T2（4000）攒钱：用户 2026-12-01 明确要求提高权重——
    # 只要机械厂还是 T1、收入养得起，就从较低余额开始攒，攒够立刻升。
    # 150 秒攒钱 + 30 秒放行循环，避免把产线整局冻死。
    mech_upgrade_cost = _mech_upgrade_cost(own)
    mech_bank_floor = max(_MECH_BANK_FLOOR, float(mech_upgrade_cost or 0) - 2000.0)
    mech_upgrade_banking = bool(
        mech_upgrade_cost is not None and defence_ready
        and not banking and not eco_hold
        # 用户反复要求机械厂升级；骚扰不断时也要能用 4 个兵顶着攒 4000。
        and (not home_threat or len(_combat_units(own)) >= 4)
        and _extractor_count(own) >= MIN_EXTRACTORS
        and _income_estimate(own) >= 9.0
        and game_s >= 180.0
        # 只在最后 2000 才停手冲刺：从 180 秒起全程冻产线会把兵力
        # 卡在 20 个（show61 两局都被 AI 的 2~4 倍兵团推平）。
        and raw_credits >= mech_bank_floor
        and raw_credits < mech_upgrade_cost
        and _bank_allowed(
            "mech_upgrade", game_s, True,
            max_streak=_bank_streak(mech_upgrade_cost - mech_bank_floor,
                                    raw_credits - mech_bank_floor,
                                    _income_estimate(own),
                                    floor=120.0, cap=300.0)))
    # 攒够就升：机械厂 T2（4000）是用户反复要求的科技台阶。买得起时
    # 不再让塔/矿/收入升级的决策先花掉这笔钱（两局实测：钱一到 4000
    # 就被别的分支截胡，机械厂整局停在 T1）。
    mech_upgrade_ready = bool(
        mech_upgrade_cost is not None and defence_ready
        and not banking and not banking_for_extractor and not eco_hold
        and (not fabricator_bank_active or home_threat)
        and raw_credits >= mech_upgrade_cost)

    # 用户反馈（2026-12-01）：整局两个工厂都停在 T1，高级兵种永远出不来。
    # 旧的升级落地条件要求“本决策没有任何建造单”，而建造分支几乎每轮都
    # 先塞一座塔/制造器，工厂升级因此永远轮不到。现在余额够就先下升级单，
    # 本决策不再开新工地（在建的继续），train_budget 会自动扣掉升级钱。
    # 用户战略：制造器是“产生钱”的建筑，优先级高于工厂 T2 升级。show58：
    # t=251 的 2000 工厂升级把 2351 余额一次花光，2200 的制造器整局没落地，
    # 收入卡在 1 座矿。买得起且有空闲建造者时，先给制造器让路。
    fabricator_floor = bool(
        _fabricator_missing(own, pending_kinds)
        and defence_ready and _extractor_count(own) >= 1
        and raw_credits >= _BUILD_PRICES["fabricator"]
        and _idle_builders(_builders(own),
                           {int(uid) for uid in (busy_builder_ids or ())}))
    tech_upgrade_planned = None
    if (defence_ready and not banking and not eco_hold
            and not mech_upgrade_banking and not mech_upgrade_ready
            and _extractor_count(own) >= MIN_EXTRACTORS
            and not fabricator_floor):
        factory_upgrade_cost = _upgrade_cost("factory", own)
        if factory_upgrade_cost is not None and raw_credits >= factory_upgrade_cost:
            upgrade = _upgrade_command("factory", own, credits=raw_credits)
            if upgrade is not None:
                planned.append(upgrade)
                tech_upgrade_planned = upgrade

    # The macro policy was trained in a simulator where one "build" decision
    # is one builder finishing one site.  In the real game every decision
    # used to place a *new* construction site, so a single builder kept
    # walking between fresh sites and nothing was ever finished (a whole 1v1
    # match ended with seven factories at 0%).  Two hard rules keep the real
    # game inside the simulator's assumptions:
    #
    #   1. no builder -> produce one first (otherwise the bot idles forever
    #      with unspent funds after its builder dies);
    #   2. an unfinished own construction site -> keep the builder on it
    #      instead of starting a new one.
    builders = _builders(own)
    # A builder walking to a site it was already sent to has action "move".
    # Only the runner knows those assignments, so it passes their ids here.
    busy_builders = {int(uid) for uid in (busy_builder_ids or ())}
    defer_turret = False
    # 机械工厂 T2 的攒钱/落地判断已提前到 ``eco_hold`` 之后（fabricator 攒钱
    # 需要知道 mech 是否在攒，反之亦然），这里不再重复定义。
    # 升级期间把目标工厂从产线里空出来：队列一直有兵时升级动作排不进去，
    # 这是工厂整局停在 T1 的直接原因（同类其它工厂照常生产）。
    _TECH_BUSY_FACTORIES.clear()
    reserve_target = None
    if tech_upgrade_planned is not None:
        reserve_target = tech_upgrade_planned
    elif mech_upgrade_cost is not None and (
            mech_upgrade_banking or raw_credits >= mech_upgrade_cost):
        reserve_target = _mech_factory_upgrade(own, credits=None)
    elif not banking and not eco_hold:
        # 陆/空工厂同理：余额接近升级价时先把目标厂空出来，队列清空后
        # 下一轮就能把 T2 升级排进去；同类其它工厂继续产兵。
        preview = _upgrade_command("factory", own, credits=None)
        if preview is not None:
            preview_cost = preview.get("cost")
            if preview_cost is None or raw_credits >= 0.7 * preview_cost:
                reserve_target = preview
    if reserve_target is not None:
        target_id = int(reserve_target.get("target_unit_id") or -1)
        if target_id >= 0:
            _TECH_BUSY_FACTORIES.add(target_id)
    # Zero income with a free pool: every credit below the 700 price belongs to
    # the extractor rebuild.  Match-35 lost its last extractor at ~t=315; the
    # balance then never crossed 700 again because a 500-credit turret (econ=4
    # fallback, t=363) and 500-credit builder orders (t=326/377/394/450) each
    # took the bank, so the bot fought the rest of the match on ~300 credits
    # and died with zero income at t=527.  Every floor that spends credits
    # consults this flag; only the empty-army tank rescue still ignores it.
    income_bank_active = bool(
        _extractor_count(own) < MIN_EXTRACTORS
        and raw_credits < _BUILD_PRICES["extractor"]
        and free_extractor_sites(obs, map_data, blocked_cells=reserved))
    # Builder replacement must still run with zero income when no builder is
    # left at all - without one the extractor can never be placed.  A spare
    # builder (MIN_BUILDERS 2) waits for the extractor instead: a 500-credit
    # train order is charged immediately, so match-35's t=468 order at 700
    # funds left 200 for a 700-credit site and the rebuild never landed.
    builder_price = _builder_offer_price(own)
    builder_charge = 0.0
    # A pending extractor site is paid when the builder arrives, so a builder
    # train charged now (500) steals the 700 the site needs.  Match-36 t=384:
    # the rebuild was ordered at exactly 700 funds, the next decision trained
    # a builder at 704, the builder arrived with 204 and the site was refused
    # (income stayed at zero until the defeat).  Treat an in-flight extractor
    # like a free pool here.
    extractor_in_flight = any("extractor" in str(kind).lower()
                              for kind in pending_kinds)
    income_floor_waiting = bool(
        builders
        and _extractor_count(own) < MIN_EXTRACTORS
        and (extractor_in_flight
             or free_extractor_sites(obs, map_data, blocked_cells=reserved))
        and raw_credits < _BUILD_PRICES["extractor"]
        + (builder_price if builder_price is not None
           else _BUILDER_FALLBACK_PRICE))
    if (len(builders) < MIN_BUILDERS and not _builder_pending(own)
            and not income_floor_waiting):
        # Re-issuing the order while the command centre is still saving for it
        # restarts the queue entry (it sat at 0.8% and was re-clicked hundreds
        # of times in show5-r20).  Submit only once, and only when the price is
        # in hand; until then ``saving_for_builder`` below holds unit
        # production so the credits actually accumulate.
        price = builder_price
        if price is not None and raw_credits >= price:
            planned.extend(_builder_production(own))
            builder_charge = price
    # A builder train is charged the moment it is queued, so the structure
    # floors below must not promise the same credits (t=487 emitted a 500
    # builder + a 700 factory + a 600 AA tower on 700 funds; both sites were
    # refused).
    spendable = max(0.0, raw_credits - builder_charge)
    if builders:
        idle = _idle_builders(builders, busy_builders)
        # At zero income the extractor rebuild must not be blocked by a builder
        # the runner believes is busy.  A turret watch whose footprint never
        # appeared (anchor drift: the bot ordered a turret at (83,78) in
        # show8-r23 at 375 s, it was refused, and the near-site block expires
        # after 25 s so the order was re-issued forever) keeps claiming every
        # builder as "busy" for up to 60 s at a time.  With no extractor and no
        # other idle builder the bot then cannot rebuild income at all.  A
        # walking builder can be re-tasked; zero income is terminal.
        # Do not fire while an extractor build is already in flight.  In
        # show12-r27 the builder was ordered to the home pool (83,77) at t=0,
        # then this override re-tasked the same builder to (65,54) and (52,49)
        # within two seconds (extractor count is still 0 until the first one
        # finishes), so the home site was abandoned and both it and (65,54)
        # timed out and got blocked - only the last pool landed.  A pending
        # extractor means income is already coming; keep the builder on it.
        extractor_pending = any(
            "extractor" in str(kind).lower() for kind in pending_kinds)
        if (not idle and _extractor_count(own) == 0
                and not extractor_pending
                and raw_credits >= _BUILD_PRICES["extractor"]
                and free_extractor_sites(obs, map_data, blocked_cells=reserved)):
            idle = list(builders)
        sites = _unfinished_sites(own)
        # Every builder with a build waypoint is already working on one site;
        # sites beyond that are orphaned (their builder died) and take
        # priority.  Otherwise an idle builder starts something new, so two
        # builders really work in parallel like the simulator's pair.
        orphaned = len(sites) - (len(builders) - len(idle))
        resume = []
        if orphaned > 0 and idle:
            resume = _resume_commands(sites[0], idle[:orphaned])
        if resume:
            planned.extend(resume)
        elif (idle and tech_upgrade_planned is None
              and not mech_upgrade_ready
              and (econ in _BUILD_ACTIONS or econ == 0)):
            # With air overhead and an AA tower already on its way, an econ=3
            # request must not turn into a plain turret (or a second AA
            # tower): 1v1zh ordered four AA towers in a single second.
            defer_turret = econ == 3 and air_threat and aa_pending
            command = None
            # Zero/near-zero income outranks every policy request.  When the
            # extractor floor cannot be placed *yet* (unaffordable or no site)
            # the credits it is banking for must not be spent on something
            # else.  In show24-r39 (match-21) both extractors died at t=352;
            # at t=372 the bot had 645 credits banked toward the 700 extractor
            # and a policy econ=3 request spent 500 of it on a turret 54 cells
            # out at (50,47).  Both builders walked there and died, the bot
            # held zero extractors until t=424, and by then the army was gone.
            # This is the build-side twin of ``saving_for_extractor``.
            extractor_floor_active = income_bank_active or bool(
                _extractor_count(own) < MIN_EXTRACTORS
                and free_extractor_sites(obs, map_data, blocked_cells=reserved))
            # The floor could not be placed this tick only because it is still
            # short of 700; hold the balance for it instead of letting a policy
            # request spend it (see the comment above).
            banking_for_extractor = bool(
                extractor_floor_active
                and raw_credits < _BUILD_PRICES["extractor"])
            # 用户反馈（2026-12-01）：资源获取太慢就多铺资源建筑。攒制造器
            # 期间也不能挡住更便宜的矿（700 vs 2200），矿多收入才滚得起来。
            if (command is None and not banking and not banking_for_extractor
                    and _extractor_count(own) < _extractor_cap(obs, map_data)
                    and free_extractor_sites(obs, map_data,
                                             blocked_cells=reserved)):
                # 用户战略（2026-12-01）：矿位不只用两个——有护卫的远处矿位
                # 也要铺（show45 六个矿位只用了 3 个）。护卫条件由
                # _resource_site 的逐点检查兜底（free_extractor_sites 返回的是
                # 计数，不是坐标；这里曾写 `[0]` 导致整局 plan_actions 抛异常）。
                command = _build_command(
                    "extractor", own, enemies, map_data,
                    air_threat=air_threat,
                    allowed_builders=idle,
                    blocked_cells=reserved,
                    early_quiet=early_quiet,
                    credits=spendable)
            if _extractor_count(own) < MIN_EXTRACTORS:
                # The income floor is paid from the raw balance, not the
                # reserve-adjusted one.  ``funds_reserve`` holds the price of
                # every site the runner submitted but has not seen yet; a
                # turret watch that never resolves (its anchor drifted, so the
                # footprint never appeared) therefore reserved 500 credits
                # forever.  In show8-r23 at 418 s the bot had 994 credits, two
                # free pools and an idle builder, but ``credits`` was 494, the
                # extractor (700) was skipped, and ``saving_for_extractor``
                # held every factory - zero income for the rest of the match.
                # A pending turret must never veto the extractor that pays for
                # it.
                command = _build_command("extractor", own, enemies, map_data,
                                         air_threat=air_threat,
                                         allowed_builders=idle,
                                         blocked_cells=reserved,
                                         early_quiet=early_quiet,
                                         credits=spendable)
            if (command is None and not banking and not banking_for_extractor
                    and _land_factory_missing(own, pending_kinds)):
                # Ground-factory floor, paid from the raw balance like the
                # extractor floor: a phantom reserve from a refused land
                # factory site held 1000 credits and suppressed its own retry
                # (show20-r35 t=108: 1130 funds, two idle builders, nothing
                # built).  Without a land factory the bot only fields air
                # units, so this preempts an air/mech factory request.
                command = _build_command(
                    "factory", own, enemies, map_data,
                    air_threat=need_aa_turret,
                    allowed_builders=idle,
                    blocked_cells=reserved,
                    credits=spendable)
            if (command is None and not banking and not banking_for_extractor
                    and _front_ground_turret_missing(own, enemies, _def_world,
                                                     pending_kinds)):
                # Home ground-turret floor.  The AI's ground raiders kill the
                # home extractor and collapse income to zero (show22-r37 t=250,
                # show23-r38 t~135).  Air is visible most decisions, so
                # ``_prefer_turret`` had been swapping every turret to an AA
                # tower that cannot shoot ground - the bot built zero ground
                # turrets in both matches while air factories (econ=7 chosen
                # 276x in match-20) got built instead.  One ground turret over
                # the nearest extractor, paid from the raw balance like the
                # other floors, preempts a factory request until it lands.
                command = _build_command(
                    "turret", own, enemies, map_data,
                    air_threat=False, force_ground=True,
                    allowed_builders=idle,
                    blocked_cells=reserved,
                    credits=spendable)
            if (command is None and not banking and not banking_for_extractor
                    and not any("factory" in str(kind).lower()
                                for kind in pending_kinds)
                    and not any(
                        getattr(unit, "building", False)
                        and "factory" in str(getattr(unit, "type", "")).lower()
                        and "experimental" not in str(
                            getattr(unit, "type", "")).lower()
                        for unit in own)
                    and _extractor_count(own) >= 1
                    and raw_credits >= _BUILD_PRICES["factory"]):
                # 产线归零重建：工厂全被拆后，政策投 0/econ 票时没有任何分支
                # 会再建厂，只剩建造者空转（match-18 t≈1713：2 个空闲建造者、
                # 890 资金、0 座工厂，部队从 7 个被打到 0 后无法补兵）。
                # 没有工厂就永远补不出兵，这一座优先于别的扩建。
                command = _build_command(
                    "factory", own, enemies, map_data,
                    air_threat=False,
                    allowed_builders=idle,
                    blocked_cells=reserved,
                    credits=spendable)
            if (command is None and not banking and not banking_for_extractor
                    and (not fabricator_bank_active
                         or raw_credits >= _BUILD_PRICES["airfactory"] + 300)
                    and _factory_count(own, "airfactory") == 0
                    and not any("airfactory" in str(kind).lower()
                                for kind in pending_kinds)
                    and defence_ready
                    and _extractor_count(own) >= 1
                    and (air_threat
                         or raw_credits >= _BUILD_PRICES["airfactory"] + 300)):
                # 用户要求（2026-12-01）：开局就要有空军。首矿+前端塔就位后，
                # 1300 余额先起空军工厂（1000），不等 2200 的制造器；敌机
                # 露头时无条件早建。制造器随后再补。
                command = _build_command(
                    "airfactory", own, enemies, map_data,
                    air_threat=False,
                    allowed_builders=idle,
                    blocked_cells=reserved,
                    credits=spendable)
            if (command is None and not banking and not banking_for_extractor
                    and (not fabricator_bank_active
                         or raw_credits >= _BUILD_PRICES["mechfactory"] + 300)
                    and _factory_count(own, "mechfactory") == 0
                    and not any("mechfactory" in str(kind).lower()
                                for kind in pending_kinds)
                    and _under_build_cap("mechfactory", own, pending_kinds)
                    and defence_ready
                    and _factory_count(own, "airfactory") >= 1
                    and (mech_wanted
                         or (game_s >= 120.0
                             and raw_credits >= _BUILD_PRICES["mechfactory"] + 300))):
                # 用户要求：各种工厂都要尽早到位并升级；空军之后补机械厂
                # （1000），机甲线是便宜的 T2 混编来源（mechGun 600 起）。
                command = _build_command(
                    "mechfactory", own, enemies, map_data,
                    air_threat=False,
                    allowed_builders=idle,
                    blocked_cells=reserved,
                    credits=spendable)
            if (command is None and not banking and not banking_for_extractor
                    and _fabricator_missing(own, pending_kinds)
                    and not any("fabricator" in str(kind).lower()
                                for kind in pending_kinds)
                    and defence_ready
                    and _extractor_count(own) >= 1):
                # 用户战略：资源制造器是“产生钱”的建筑，优先级高于扩建工厂/
                # 海厂/修理湾。show59 match-8：t=651 有 7727 余额、两名空闲建造
                # 者，制造器却被“第二座空厂”分支截胡，直到 t=1205 才落地——
                # 整局收入只有一座 T3 矿。缺制造器时先补它；买不起会自然落到
                # 后面的分支/攒钱逻辑。旧分支的 mech_upgrade_ready 门槛也已
                # 去掉：余额同时够机械厂 T2 和制造器时，先要产生钱的。
                command = _build_command(
                    "fabricator", own, enemies, map_data,
                    air_threat=False,
                    allowed_builders=idle,
                    blocked_cells=reserved,
                    credits=spendable)
            if (command is None and not banking and not banking_for_extractor
                    and not mech_upgrade_banking
                    and 1 <= _factory_count(own, "airfactory")
                    < _dynamic_factory_cap("airfactory", own)
                    and not any("airfactory" in str(kind).lower()
                                for kind in pending_kinds)
                    and defence_ready and _extractor_count(own) >= 1
                    and income_healthy
                    and game_s >= 240.0
                    and raw_credits >= _BUILD_PRICES["airfactory"] + 400):
                # 用户反馈（2026-12-01）：空军兵种太单一。升级机场解锁高级机种
                # 之外，经济起来后补第二座机场，让制空/对地/运输能同时排产。
                command = _build_command(
                    "airfactory", own, enemies, map_data,
                    air_threat=False,
                    allowed_builders=idle,
                    blocked_cells=reserved,
                    credits=spendable)
            if (command is None and not banking and not banking_for_extractor
                    and not mech_upgrade_banking
                    and not _fabricator_missing(own, pending_kinds)
                    and _factory_count(own, "factory")
                    < 2 + int(game_s // 600)
                    and _under_build_cap("factory", own, pending_kinds)
                    and defence_ready and _extractor_count(own) >= 1
                    and income_healthy
                    and raw_credits >= _BUILD_PRICES["factory"] + 900):
                # 内置 AI 900s 时已经 4 座陆工厂；我们只有 1 座时产线数量
                # 永远追不上（本局 28 兵 vs 87）。按时间和余额补陆工厂。
                # 门槛 1 座矿即可（show49 因为要 2 座矿、全局只有 1 座，
                # 第二条陆产线一直没铺）。
                command = _build_command(
                    "factory", own, enemies, map_data,
                    air_threat=False,
                    allowed_builders=idle,
                    blocked_cells=reserved,
                    credits=spendable)
            if (command is None and not banking and not banking_for_extractor
                    and not mech_upgrade_banking
                    and _named_structure_count(own, "repairbay") < _REPAIR_BAY_CAP
                    and not any("repairbay" in str(kind).lower()
                                for kind in pending_kinds)
                    and not _fabricator_missing(own, pending_kinds)
                    and defence_ready
                    and _extractor_count(own) >= 1
                    and income_healthy
                    and raw_credits >= _BUILD_PRICES["repairbay"] + 200):
                # 用户要求（2026-12-01）：修复湾能治疗，权重放大、可以多造几座。
                # 建筑和部队回血让前线塔阵与残兵可持续消耗；不再因为正在
                # 攒制造器就完全停建（fabricator_bank_active 不再一票否决）。
                command = _build_command(
                    "repairbay", own, enemies, map_data,
                    air_threat=False,
                    allowed_builders=idle,
                    blocked_cells=reserved,
                    credits=spendable)
            if (command is None and not banking and not banking_for_extractor
                    and not mech_upgrade_banking
                    and not _fabricator_missing(own, pending_kinds)
                    and _named_structure_count(own, "laserdefence")
                    < _LASER_DEFENCE_CAP
                    and not any("laserdefence" in str(kind).lower()
                                for kind in pending_kinds)
                    and defence_ready
                    and _extractor_count(own) >= 1
                    and income_healthy
                    and (_COMBAT_STATE.get("cats", {}).get("ranged", 0) >= 1
                         or _COMBAT_STATE.get("cats", {}).get("heavy", 0) >= 2
                         or game_s >= 420.0)
                    and raw_credits >= _BUILD_PRICES["laserdefence"] + 300):
                # 激光防御塔（1200）：拦截来袭炮弹，专治 AI 的炮兵/导弹车
                # 在塔射程外拆矿拆塔。敌人远程火力露头就建；中后期至少
                # 一座作为底层防御，之后和其它建筑一样照常升级。
                command = _build_command(
                    "laserdefence", own, enemies, map_data,
                    air_threat=False,
                    allowed_builders=idle,
                    blocked_cells=reserved,
                    credits=spendable)
            if (command is None and not banking and not banking_for_extractor
                    and not mech_upgrade_banking
                    and _named_structure_count(own, "seafactory") == 0
                    and not any("seafactory" in str(kind).lower()
                                for kind in pending_kinds)
                    and defence_ready and _extractor_count(own) >= 1
                    # 收入骨架没起来时别先下海：match-39 只有 1 座矿、30/s，
                    # 却先掏 1000 建海工厂，结果 12 个兵被 AI 100+ 兵推平。
                    and (_extractor_count(own) >= 2
                         or _income_estimate(own) >= 40.0)
                    and _map_has_water(_def_world)
                    and (_enemy_water_count(enemies) > 0 or game_s >= 180.0)
                    and raw_credits >= _BUILD_PRICES["seafactory"] + 400):
                # 用户要求（2026-12-01）：敌人出海军，自己也要学会下海。
                # 水图上先起一座海工厂，之后由海工厂按敌方构成出兵；
                # 敌人水面单位露头时不再等时间门槛。
                command = _build_command(
                    "seafactory", own, enemies, map_data,
                    air_threat=False,
                    allowed_builders=idle,
                    blocked_cells=reserved,
                    credits=spendable)
            if (command is None and not banking and not banking_for_extractor
                    and not mech_upgrade_banking and not mech_upgrade_ready
                    and _fabricator_missing(own, pending_kinds)
                    and defence_ready
                    and _extractor_count(own) >= 1):
                # 用户战略：经济开局先铺资源制造器（fabricator，2/s，可再升级），
                # 但等矿旁地面塔+防空就位后再下。塔阵已就位时门口有骚扰也照建：
                # match-39 因 home_threat 从 t=194 起几乎全程为真，fabricator
                # 整局没能开建，收入封顶在 2 座 T2 矿。
                command = _build_command(
                    "fabricator", own, enemies, map_data,
                    air_threat=False,
                    allowed_builders=idle,
                    blocked_cells=reserved,
                    credits=spendable)
            if (command is None and not banking and not banking_for_extractor
                    and not eco_hold and not mech_upgrade_banking
                    and not _fabricator_missing(own, pending_kinds)
                    and not any("fabricator" in str(kind).lower()
                                for kind in pending_kinds)
                    and _fabricator_count(own) < _fabricator_target(own, game_s)
                    and defence_ready
                    and (not home_threat
                         or len(_combat_units(own)) >= _OPENING_GARRISON_MAX)
                    and raw_credits >= _BUILD_PRICES["fabricator"]):
                # 用户战略（2026-12-01）：资源不够就继续补制造器，按目标数
                # 扩容（每 4 分钟 +1，矿多再 +1）。第一座之后只要防线稳、
                # 余额过线就再加一座，收入是滚雪球的。
                command = _build_command(
                    "fabricator", own, enemies, map_data,
                    air_threat=False,
                    allowed_builders=idle,
                    blocked_cells=reserved,
                    credits=spendable)
            if (command is None and not banking and not banking_for_extractor
                    and not eco_hold and not mech_upgrade_banking
                    and not fabricator_bank_active
                    and not _fabricator_missing(own, pending_kinds)
                    and not any("fabricator" in str(kind).lower()
                                for kind in pending_kinds)
                    and not any(("factory" in str(kind).lower())
                                for kind in pending_kinds)
                    and defence_ready
                    and raw_credits >= 2200.0):
                # 用户战略（2026-12-01）：制造器多了、余额用不完时继续补
                # 陆/空/机械工厂，按缺口轮转，而不是每家一座就收手。
                extra = _surplus_factory_choice(own, pending_kinds)
                if extra is not None:
                    command = _build_command(
                        extra, own, enemies, map_data,
                        air_threat=False,
                        allowed_builders=idle,
                        blocked_cells=reserved,
                        credits=spendable)
            if (command is None and not banking and not banking_for_extractor
                    and not eco_hold and not mech_upgrade_banking
                    and not fabricator_bank_active
                    and _named_structure_count(own, "experimentallandfactory") == 0
                    and not any("experimental" in str(kind).lower()
                                for kind in pending_kinds)
                    and defence_ready
                    and game_s >= 900.0
                    and raw_credits >= 12000.0):
                # 用户要求：余额长期用不完时试新建筑。实验工厂 11000，
                # 排在制造器/工厂补齐之后、修复湾之前。
                command = _build_command(
                    "experimental", own, enemies, map_data,
                    air_threat=False,
                    allowed_builders=idle,
                    blocked_cells=reserved,
                    credits=spendable)
            if (command is None and not banking and not banking_for_extractor
                    and not eco_hold
                    and (_as_int(produce) == 10 or mech_wanted)
                    and _factory_count(own, "mechfactory") == 0
                    and not any("mechfactory" in str(kind).lower()
                                for kind in pending_kinds)
                    and _under_build_cap("mechfactory", own, pending_kinds)
                    and not fabricator_bank_active):
                # Mech-factory floor.  The production head votes "mech" on
                # most decisions once it has seen a T1 army (36 times in the
                # first 160 s of match-31) and every one of those votes used to
                # emit nothing, because no factory could build the class.  A
                # 1000-credit mech factory unlocks mechGun (600), mechMissile
                # (900, AA, 190 range) and mechArtillery (1400, 290 range) at
                # tech level 1 - the cheapest path to the AI's unit quality,
                # far below the 2000-credit land-factory T2 upgrade the policy
                # almost never votes for.  Paid from the raw balance like the
                # other floors.
                command = _build_command(
                    "mechfactory", own, enemies, map_data,
                    air_threat=False,
                    allowed_builders=idle,
                    blocked_cells=reserved,
                    credits=spendable)
            if (command is None and econ in _BUILD_ACTIONS and not defer_turret
                    and not banking_for_extractor and not eco_hold
                    and (not mech_upgrade_banking
                         or _BUILD_ACTIONS[econ] in ("extractor", "fabricator"))
                    and (not fabricator_bank_active
                         or (home_threat
                             and _BUILD_ACTIONS[econ] in ("turret",
                                                          "aaturret",
                                                          "laserdefence",
                                                          "repairbay")))):
                base = _BUILD_ACTIONS[econ]
                if (base in ("turret", "aaturret", "laserdefence")
                        and not defence_requested):
                    command = None  # 塔已经够用：这笔钱留给经济/部队
                elif _under_build_cap(base, own, pending_kinds):
                    command = _build_command(base, own, enemies, map_data,
                                             air_threat=need_aa_turret,
                                             allowed_builders=idle,
                                             blocked_cells=reserved,
                                             credits=credits)
            if (command is None and econ in _BUILD_ACTIONS
                    and not eco_hold
                    and _BUILD_ACTIONS[econ] == "extractor"):
                # Every pool inside the safe radius is already taken: the
                # closest realisation of "more income" is the extractor
                # upgrade, which is exactly what the built-in AI runs once a
                # map is saturated (its intent lists T2/T3 extractors).  In
                # real 1v1s the student kept asking for extractors with 3k
                # credits in the bank and the idle builders did nothing.
                command = _upgrade_command(
                    "extractor", own, credits=credits,
                    skip=lambda unit: _upgrade_risk(unit, "extractor", own,
                                                    enemies, map_data))
            wanted_price = (_BUILD_PRICES.get(_BUILD_ACTIONS[econ])
                            if econ in _BUILD_ACTIONS else None)
            if (command is None and econ in _BUILD_ACTIONS and not defer_turret
                    and not banking_for_extractor and not fabricator_bank_active
                    and not eco_hold
                    and (wanted_price is None or credits >= wanted_price)):
                # The requested structure may simply not fit anywhere.  On
                # Dire_Straight only two pools sit within the safe extractor
                # radius, so a sim-trained "build extractors" choice would
                # otherwise idle the builder and the whole economy for the
                # rest of the match (observed in 1v1s).  Spend it on the
                # next structure instead, still under the safe-site rules.
                # Only substitute when the wanted building is *affordable* but
                # has no site.  An unaffordable request (e.g. a 1200 air
                # factory at 900 funds) must fall through to
                # ``saving_for_request`` and bank for its own price; otherwise
                # the fallback bought a 1000 land factory on the same cells the
                # air factory needed and the air factory was never built
                # (show16-r31, econ=7 chosen ~97x).
                command = _fallback_build(
                    _BUILD_ACTIONS[econ], own, enemies, map_data,
                    air_threat=need_aa_turret, allowed_builders=idle,
                    blocked_cells=reserved,
                    game_s=float(getattr(obs, "game_s", 0.0) or 0.0),
                    allow_turret=army == 0, credits=credits)
            if (command is None and not banking and not banking_for_extractor
                    and not eco_hold and not fabricator_bank_active
                    and (not mech_upgrade_banking or home_threat)
                    and idle and not any(c.get("kind") == "build"
                                         for c in planned)
                    and _defence_ring_missing(
                        own, enemies, _def_world, pending_kinds,
                        escalate=home_threat
                        or game_s >= _TURRET_ESCALATE_S)
                    and (not _fabricator_missing(own, pending_kinds)
                         or raw_credits >= _BUILD_PRICES["fabricator"]
                         + _BUILD_PRICES["turret"])):
                # 用户战略：关键矿位不止一座塔，吃紧/中后期再补一座；
                # 判断标准是每矿 2~3 座，而不是空闲就无限造塔。资源制造器
                # 优先于加塔，别把它的钱花掉。
                turret_credits = max(0.0, spendable
                                     - (_FABRICATOR_BANK_FLOOR
                                        if _fabricator_missing(own, pending_kinds)
                                        else 0.0))
                command = _build_command(
                    "turret", own, enemies, map_data,
                    air_threat=need_aa_turret, force_ground=not need_aa_turret,
                    allowed_builders=idle,
                    blocked_cells=reserved,
                    credits=turret_credits)
            if command is not None:
                planned.append(command)

    forward = _forward_turret_build(planned, own)
    if forward is not None:
        planned.extend(_escort_commands(own, forward, _FORWARD_ESCORT))

    # 远矿和远塔一样要护送：收入是本局唯一的翻盘点，39 格外的矿池要
    # 穿过中场（show52 建造者反复死在远矿路上，收入整局卡在 1 座矿）。
    pool_build = _far_extractor_build(planned, own)
    # 有敌机时也得派：show55 里 AI 早期就出直升机，air_threat 为真把护送
    # 整条掐掉，建造者 39 格独行反复死，收入仍卡在 1 座矿。地面护送至少
    # 能挡地面骚扰，跟防空留守不冲突。
    if (pool_build is not None
            and len(_combat_units(own)) >= _FAR_POOL_ESCORT_ARMY):
        planned.extend(_escort_commands(own, pool_build, _FAR_POOL_ESCORT))

    if (saturated_upgrade is not None
            and not mech_upgrade_ready and not mech_upgrade_banking
            and not any(c.get("kind") in ("build", "upgrade") for c in planned)
            and raw_credits >= (upgrade_cost or 0)):
        # The map is full and the T2 is affordable: place it even though the
        # policy did not ask (it almost never picks econ=4).  This is the only
        # way income grows past two T1 extractors on Dire_Straight.
        planned.append(dict(saturated_upgrade, x=int(saturated_upgrade["x"]),
                            y=int(saturated_upgrade["y"])))

    # 收入升级攒够了就落：不等政策投票，这是矿位铺满后唯一的收入增长。
    if (income_upgrade is not None and income_upgrade_cost is not None
            and raw_credits >= income_upgrade_cost
            and not mech_upgrade_ready and not mech_upgrade_banking
            and not any(c.get("kind") in ("build", "upgrade")
                        for c in planned)):
        planned.append(dict(income_upgrade, x=int(income_upgrade["x"]),
                            y=int(income_upgrade["y"])))

    if (econ in _UPGRADE_ACTIONS and not eco_hold
            and not mech_upgrade_ready
            # 机械厂 T2 攒钱期任何升级都不下（收入升级会另占窗口；
            # 旧条件只挡 factory，econ=4 的 1400/4000 仍会把 4000 花掉）。
            and not mech_upgrade_banking):
        _policy_base = _UPGRADE_ACTIONS[econ]
        command = _upgrade_command(
            _policy_base, own,
            credits=float(getattr(obs, "funds", 0.0) or 0.0),
            skip=(lambda unit, _base=_policy_base:
                  _upgrade_risk(unit, _base, own, enemies, map_data))
            if _policy_base in ("extractor", "fabricator") else None)
        if (command is not None
                and _UPGRADE_ACTIONS[econ] == "extractor"
                and _fabricator_missing(own, pending_kinds)
                and "t3" in str(command.get("building", "")).lower()):
            command = None  # 制造器优先，见上方 T3 门槛
        if command is not None:
            planned.append(command)
        elif not banking:
            # Nothing of that class can be upgraded (none built yet, or all at
            # the top tier).  Do not let the idle builder sit on a pile of
            # credits: spend it on the next economy structure instead.  The
            # user rule is "with resources, upgrade and produce, never just
            # sit on buildings".
            idle = _idle_builders(builders, busy_builders)
            wanted = _UPGRADE_ACTIONS[econ]
            command = None
            if idle and not any(c.get("kind") == "build" for c in planned):
                # econ=4 ("upgrade extractor") with every extractor destroyed
                # is a *rebuild*, not an upgrade.  ``_fallback_build`` never
                # returns an extractor for the wanted base, so the bot sat on
                # 1.1k credits and one idle builder with zero income for the
                # rest of the match (show7-r22 from 361 s).  Place the pool
                # directly; the min-extractor floor then restores income.
                if wanted == "extractor" and _extractor_count(own) < MIN_EXTRACTORS:
                    command = _build_command(
                        "extractor", own, enemies, map_data,
                        air_threat=need_aa_turret, allowed_builders=idle,
                        blocked_cells=reserved, early_quiet=early_quiet,
                        credits=spendable)
                if (command is None and not income_bank_active):
                    # While the income bank is still short of the 700 the
                    # fallback must not spend it on a substitute structure:
                    # match-35's econ=4 at t=358 turned into a 500-credit
                    # turret and the rebuild never happened (defeat at t=527
                    # with zero income).  The fallback never returns an
                    # extractor, so waiting is the only useful action.
                    command = _fallback_build(
                        wanted, own, enemies, map_data,
                        air_threat=need_aa_turret, allowed_builders=idle,
                        blocked_cells=reserved,
                        game_s=float(getattr(obs, "game_s", 0.0) or 0.0),
                        allow_turret=army == 0, credits=credits)
            if command is not None:
                planned.append(command)

    # 用户战略：炮台/防空塔也要升级，T1 塔守不住 AI 的 T2/T3 推进。
    # 门口有敌人时正是最需要升级的时候，不因 home_threat 冻结；也不给
    # fabricator 留缓冲——match-39 门槛被抬到 2400，四座塔整局停在 T1，
    # 被逐个拆掉，矿也跟着丢。
    defence_cost = _upgrade_cost("turret", own)
    if (defence_cost is not None and defence_ready
            and not banking and not banking_for_extractor and not eco_hold
            and (not fabricator_bank_active or home_threat)
            # 机械厂 T2 攒钱期不让塔升级截胡（show60：4000 一到就被 1600
            # 的塔升级先花掉）；门口真被压时例外。
            and (not mech_upgrade_banking or home_threat)
            and not mech_upgrade_ready
            and not any(c.get("kind") in ("build", "upgrade") for c in planned)
            and raw_credits >= max(defence_cost, _DEFENCE_UPGRADE_FLOOR)):
        command = _upgrade_command("turret", own, credits=raw_credits,
                                   game_s=game_s)
        if command is not None:
            planned.append(command)

    # 用户战略：陆军/空军/机械工厂也要升级，而不是一直产 T1 坦克。工厂升级
    # 解锁高级兵种；防线就位、没在为经济目标攒钱时，余额够就直接升级。
    factory_upgrade_cost = _upgrade_cost("factory", own)
    if (factory_upgrade_cost is not None and defence_ready
            and not banking and not banking_for_extractor and not eco_hold
            and not mech_upgrade_banking and not mech_upgrade_ready
            and (not fabricator_bank_active or home_threat)
            and not any(c.get("kind") in ("build", "upgrade") for c in planned)
            and raw_credits >= factory_upgrade_cost):
        command = _upgrade_command("factory", own, credits=raw_credits)
        if command is not None:
            planned.append(command)

    # 机械工厂 T2（4000）只攒钱不下单的 bug：mech_upgrade_banking 会在
    # 2600~4000 停止产兵攒钱，但攒够后没有任何分支真正发出升级命令
    # （show49 整局 mechFactory 停在 T1，T2 机甲一次没出）。这里补上落地。
    if (mech_upgrade_cost is not None and defence_ready
            and not banking and not banking_for_extractor and not eco_hold
            and (not fabricator_bank_active or home_threat)
            and not any(c.get("kind") in ("build", "upgrade") for c in planned)
            and raw_credits >= mech_upgrade_cost):
        command = _mech_factory_upgrade(own, credits=raw_credits)
        if command is not None:
            planned.append(command)

    # 用户要求（2026-12-02）：海军基地也要升级。海工厂 T2（2000）解锁
    # heavyAAShip/heavyBattleship/heavySub/nautilus 与实验航母；旧逻辑里
    # seafactory 既不在 factory 升级类里，也没有专门分支，永远停在 T1。
    sea_cost = _sea_factory_upgrade_cost(own)
    if (sea_cost is not None and defence_ready
            and not banking and not banking_for_extractor and not eco_hold
            and (not fabricator_bank_active or home_threat)
            and not mech_upgrade_banking and not mech_upgrade_ready
            and not any(c.get("kind") in ("build", "upgrade") for c in planned)
            and raw_credits >= sea_cost):
        command = _sea_factory_upgrade(own, credits=raw_credits)
        if command is not None:
            planned.append(command)
            print(f"sea-upgrade t={game_s:.0f} "
                  f"cost={command.get('cost')}", flush=True)

    # 用户反馈（2026-12-01）：激光防御塔也要像其它建筑一样升级（射程/充能/
    # 血量），不能每次加新东西就忘了升级这一层。
    laser_cost = _laser_defence_upgrade_cost(own)
    if (laser_cost is not None and defence_ready
            and not banking and not banking_for_extractor and not eco_hold
            and not mech_upgrade_banking and not mech_upgrade_ready
            and not any(c.get("kind") in ("build", "upgrade") for c in planned)
            and raw_credits >= laser_cost):
        command = _laser_defence_upgrade(own, credits=raw_credits)
        if command is not None:
            planned.append(command)

    # The macro asked for a structure that would fit but is not affordable
    # yet.  In real 1v1s the factories kept buying tanks with every credit and
    # the idle builders never got the 700/1000 for the requested building:
    # median funds at an unfulfilled build decision were ~300.  Holding
    # production until the requested structure is paid for is how the
    # built-in AI grows (it banks for extractors and upgrades).
    planned_structure = any(command.get("kind") in ("build", "upgrade")
                            for command in planned)
    saving_for_request = False
    if (econ in _BUILD_ACTIONS and not planned_structure
            and not defer_turret and not banking
            and not banking_for_extractor and not eco_hold):
        price = _BUILD_PRICES.get(_BUILD_ACTIONS[econ])
        idle = _idle_builders(builders, busy_builders)
        # Never freeze production for an expensive set piece (a command
        # centre or experimental factory would hold the army forever).
        if (price is not None and price <= _SAVE_FOR_REQUEST_MAX
                and idle and credits < price):
            saving_for_request = _build_command(
                _BUILD_ACTIONS[econ], own, enemies, map_data,
                air_threat=need_aa_turret, allowed_builders=idle,
                blocked_cells=reserved, early_quiet=early_quiet,
                credits=price) is not None

    # While banking for an upgrade the factories stay idle on purpose; the
    # movement orders below still run.  With the real-game policy the factory
    # decision is its own head: ``army`` then only means stance (0/3/4), and
    # keeping production tied to it left three factories idle at 95 s.
    if produce is None:
        produce = army
    else:
        produce = _as_int(produce)
    # 攒钱期间停兵：收入低时边攒边花永远到不了目标（本局 1 矿 12/s，
    # 制造器 2200 和机甲 4000 整局没落地，funds 在 350~2200 间反复被坦克
    # 吃掉）。兵力低于最低护卫规模时先补兵，别为了攒钱被一波推死；
    # 门口真被打了也恢复产兵自保。
    bank_freeze = bool(
        (mech_upgrade_banking or fabricator_bank_active or eco_bank_active)
        # 门口骚扰不断时也要能攒：show60 的 home_threat 几乎恒真，旧条件
        # 让 4000 的资金目标整局冻不上；4 个兵 + 塔阵能顶住零散骚扰。
        and (not home_threat or len(_combat_units(own)) >= 4)
        and len(_combat_units(own)) >= _FAR_POOL_ESCORT_ARMY)
    if banking or bank_freeze:
        produce = 0

    # Air defence outranks routine production.  With enemy air in sight and no
    # hull that can shoot at it, a factory that keeps pumping tanks loses the
    # match (observed live: three factories, 375 credits, three enemy aircraft,
    # zero AA).  While the AA hull is unaffordable, leave the factories idle
    # so the credits accumulate for it.
    # ``aa_missing`` is the *hard* AA emergency: no AA hull at all while air is
    # in sight, so hold production until one is affordable.  A thin screen is
    # handled one layer down in ``_train_commands`` (its target scales with the
    # visible air count), but the budget gate defeated that: match-34 kept two
    # scouts against up to five visible aircraft because the 350-credit tanks
    # bought at every 400-600 peak left the 700-credit scout unaffordable for
    # the whole match.  The bank now also holds the last ``_AA_BANK_MARGIN``
    # credits before the hull price, so the screen thickens on the next peak;
    # below that the army keeps spending normally.
    aa_target = max(_AA_MIN_WITH_AIR, enemy_air) if air_threat else 0
    aa_short = bool(air_threat and not banking
                    and _aa_unit_count(own) < aa_target)
    aa_missing = bool(air_threat and not _aa_unit_count(own) and not banking)
    aa_price = _aa_price(own) if aa_short else None
    # Judge affordability on the raw balance, not the reserve-reduced one.  The
    # reserve holds the price of every submitted-but-unseen site; a watch that
    # never resolves (anchor drift, refused site) pins it forever, and this is
    # the one floor that also *blocks its own production* below (``not
    # saving_for_aa`` at the ``_aa_production`` call), so a phantom reserve
    # deadlocks it: credits < 700 -> "saving for AA" -> production frozen ->
    # AA never ordered -> reserve never clears.  Measured in show26-r41
    # (match-23): 74% of decisions with funds >= 400 and a land factory present
    # emitted neither a build nor a train, 184 of them sitting at one extractor
    # with 400-700 funds and zero scouts against visible air.  The extractor and
    # builder floors already use ``raw_credits`` for the same reason.
    saving_for_aa = bool(
        aa_short and aa_price is not None and raw_credits < aa_price
        and (aa_missing
             or raw_credits >= aa_price - _AA_BANK_MARGIN))
    # Same idea for the economy floor: an extractor costs 700 and the
    # factories would otherwise spend every credit first.  The reserve holds
    # while an extractor is missing *and* a free pool exists, even when the
    # builder is already walking to it: in show7-r22 the 442 s rebuild order
    # was accepted with 882 credits, but the factories trained units down to
    # 479 before the builder arrived and the site was never placed, so income
    # stayed at zero.  Holding production until the pool is up is the whole
    # point of the floor.
    saving_for_extractor = bool(
        not saving_for_aa and _extractor_count(own) < MIN_EXTRACTORS
        and not banking
        and raw_credits < _BUILD_PRICES["extractor"]
        and free_extractor_sites(obs, map_data, blocked_cells=reserved))
    # Any *major* structure build in flight (emitted this decision or submitted
    # and waiting to appear) must keep its price out of the factories' hands.
    # Only extractors used to get this guard.  Match-31 (t=172): a mechFactory
    # was submitted with 1102 credits and the same decision trained three
    # tanks; the builder arrived with 48 credits, the game would not start the
    # construction, the watch timed out as "refused" and its whole 3x5
    # footprint was blocked for 90 s.  Same mechanism as show11-r26's
    # extractor, so apply it to every structure that costs at least a factory:
    # hold production while the balance is below price + two tanks (one burst
    # of the factories).  Cheap turrets are exempt - their sites are frequent
    # and losing one is not worth freezing the army.
    structure_build_price = 0.0
    for command in planned:
        if command.get("kind") != "build":
            continue
        price = _structure_price(command.get("building"))
        if price is not None and price >= 700.0:
            structure_build_price = max(structure_build_price, price)
    for kind in pending_kinds:
        price = _structure_price(kind)
        if price is not None and price >= 700.0:
            structure_build_price = max(structure_build_price, price)
    floor_build_pending = bool(
        structure_build_price > 0
        and raw_credits < structure_build_price + 2 * _TANK_PRICE)
    if floor_build_pending:
        # 实时动态：待建结构不能把产兵无限冻结。实测 t=917 一座 1200 的
        # 激光塔要求余额 ≥2600，兵力停在 11 而收入已 35/s。攒 60 秒后
        # 强制放开 20 秒产兵，结构价本身仍留在预算里。
        floor_build_pending = _bank_allowed(
            "floor_build", game_s, True, max_streak=60.0, cooldown=20.0)
    # Builder replacement costs 500 and the combat factories spend every credit
    # first, so the command centre's builder order sat at 0.8% progress for the
    # rest of the match while builders stayed at zero (measured in show5-r20:
    # builders died at 255 s, the order was submitted 564 times, none spawned,
    # every construction rule was then dead for 300 s).  Hold unit production
    # until the replacement builder is paid for, exactly like the extractor
    # floor; without builders the economy cannot grow at all.
    # A builder in a queue is funded gradually; while it exists (or a free
    # producer could take the order) hold unit production until it is paid.
    builder_pending = _builder_pending(own)
    builder_price = _builder_offer_price(own)
    saving_for_builder = bool(
        not saving_for_aa and not saving_for_extractor and not banking
        and len(_builders(own)) < MIN_BUILDERS
        and (builder_pending or builder_price is not None)
        and raw_credits < (builder_price if builder_price is not None
                           else _BUILDER_FALLBACK_PRICE))
    # Final stretch toward the mech factory: once the recent-vote memory says
    # mech is wanted and the balance is already close to the 1000-credit price,
    # pause the factories for the last few hundred credits (match-32 burned
    # every 999-credit peak down to 324 before the next mech vote).  Only when
    # an idle builder could actually place the site now: a bank for a factory
    # that cannot be built would starve the army for nothing.  The empty-army
    # override below deliberately ignores this pause, like the extractor and
    # builder saves: no army means no game.
    saving_for_mech = False
    if (mech_wanted and not banking
            and not saving_for_aa and not saving_for_extractor
            and not saving_for_builder and not saving_for_request
            and _MECH_BANK_FLOOR <= raw_credits < _BUILD_PRICES["mechfactory"]):
        idle = _idle_builders(builders, busy_builders)
        if idle:
            saving_for_mech = _build_command(
                "mechfactory", own, enemies, map_data, air_threat=False,
                allowed_builders=idle, blocked_cells=reserved,
                credits=_BUILD_PRICES["mechfactory"]) is not None
    # Same last-stretch bank for the first mech hull once the factory stands.
    # Match-34: 33 mech votes after t=415, every mechGun order skipped at funds
    # 18-560 because tanks took every 350-credit peak first.  Hold only the
    # last ``_MECH_HULL_BANK_MARGIN`` credits; a live army keeps growing below
    # that, and an empty army keeps the tank rescue below.
    saving_for_mech_unit = bool(
        mech_hull_wanted and not banking
        and not saving_for_aa and not saving_for_extractor
        and not saving_for_builder and not saving_for_request
        and not floor_build_pending and _combat_units(own)
        and mech_hull_price is not None
        and mech_hull_price - _MECH_HULL_BANK_MARGIN <= raw_credits
        < mech_hull_price)
    # 用户战略：资源制造器是下一个经济目标时，余额到 700 后暂停产兵攒到 2200。
    # 防线（矿旁地面塔+防空）建成即视为“守得住”，门口有骚扰也照攒：match-39
    # 的 home_threat 从 t≈194 起几乎恒真，1400 起攒的下限导致整局没钱开建。
    fabricator_repeat_wanted = bool(
        not _fabricator_missing(own, pending_kinds)
        and _fabricator_count(own) < _fabricator_target(own, game_s))
    saving_for_fabricator = bool(
        (_fabricator_missing(own, pending_kinds) or fabricator_repeat_wanted)
        and defence_ready
        and _extractor_count(own) >= 1
        # 敌人已经打到门口且兵力不足时先产兵，不为制造器停厂。
        and (not home_threat
             or len(_combat_units(own)) >= _OPENING_GARRISON_MAX)
        # 只有前两座（或余额已接近价格）才停产攒钱。后期目标随分钟数涨到
        # 5 座，若每次缺制造器就冻结全部产线，余额永远在 350~2200 之间
        # 打转，兵力整局停在 25 个（本局实测）。
        and (_fabricator_count(own) < 2
             or raw_credits >= _BUILD_PRICES["fabricator"] - 600)
        and not banking and not saving_for_aa and not saving_for_extractor
        and not saving_for_builder and not saving_for_request
        and _FABRICATOR_BANK_FLOOR <= raw_credits
        < _BUILD_PRICES["fabricator"]
        and _bank_allowed("fabricator", game_s, True, max_streak=120.0))
    # 用户战略：工厂升级也是经济目标——余额到下限就停 T1 产线，攒够直接升级
    # （高级兵种价值高于一辆低级坦克）。T2 工厂升级 2000 是最贵的一项，所以
    # 从 200 起就按比例留钱：只按固定 1200 下限攒，余额在 700~1200 之间
    # 永远到不了 2000（show45 整局工厂停在 T1）。
    saving_for_factory_upgrade = bool(
        factory_upgrade_cost is not None and defence_ready
        and not banking and not banking_for_extractor and not eco_hold
        and _combat_units(own)
        # 只在离升级价最后 1000 时停线，别从 1200 就开始冻产线：那样余额
        # 长期停在 1200~4000，兵力被对手越拉越开（本局实测 25 vs 80）。
        and max(0.0, factory_upgrade_cost - 1000.0) <= raw_credits
        < factory_upgrade_cost
        and _bank_allowed("factory_upgrade", game_s, True, max_streak=90.0))
    if (saving_for_aa or saving_for_extractor or saving_for_builder
            or saving_for_request or floor_build_pending or saving_for_mech
            or saving_for_mech_unit or saving_for_fabricator or eco_bank_active
            or saving_for_factory_upgrade):
        produce = 0
    # 用户战略：经济开局缓出部队。防线未成型前不产兵；成型后开局窗口内也只
    # 维持一个小队（防空屏短缺时例外），先自保再进攻。
    opening_army_hold = bool(
        not home_threat and game_s < _ECONOMY_OPENING_UNTIL_S
        and (not defence_ready
             or len(_combat_units(own)) >= _OPENING_GARRISON_MAX))
    if opening_army_hold and not aa_short:
        produce = 0
    # 用户战略（多次强调，2026-12-01）：经济建筑/升级没补齐时，收入优先
    # 攒着建设（制造器多造、升级），不是每一笔钱都变成本局里无用的兵。
    # 只有在门口真被压且驻军不足、或完全没防空时才放行产兵。
    # 只在开局用“停训攒经济”；中后期经济目标靠 treasury 预留比例实现。
    # 否则制造器目标随分钟数上涨（show45 t≈4677 起 4/5 制造器恒缺），
    # 产线被无限冻结：40 分钟零训练、6200 资金闲置、两个建造者空转。
    economy_investing = bool(
        game_s < _ECONOMY_OPENING_UNTIL_S
        and defence_ready and _extractor_count(own) >= 1
        and (_fabricator_missing(own, pending_kinds)
             or _fabricator_count(own) < _fabricator_target(own, game_s)
             or eco_bank_active or saving_for_factory_upgrade)
        and (not home_threat
             or len(_combat_units(own)) >= _OPENING_GARRISON_MAX))
    if economy_investing and not aa_short:
        produce = 0
    # Do not hoard: on a rich state the policy has never seen (fogged rich
    # maps) its production head answers "none" and every factory sits idle
    # (Hills: 10-14k credits unspent from 240 s while the army stayed at 0).
    idle_factory = any(
        getattr(unit, "building", False)
        and "Factory" in getattr(unit, "type", "")
        and float(getattr(unit, "progress", 1.0)) >= 1.0
        and not (getattr(unit, "production_queue", ()) or ())
        for unit in own)
    idle_air_factory = any(
        getattr(unit, "building", False)
        and "airfactory" in str(getattr(unit, "type", "")).lower()
        and float(getattr(unit, "progress", 1.0)) >= 1.0
        and not (getattr(unit, "production_queue", ()) or ())
        for unit in own)
    if (produce == 0 and idle_factory and credits >= _RICH_IDLE_FUNDS
            and not banking and not saving_for_aa
            and not saving_for_extractor and not saving_for_builder
            and not saving_for_request and not floor_build_pending
            and not eco_hold and not saving_for_factory_upgrade
            and not bank_freeze
            and not opening_army_hold and not economy_investing):
        if idle_air_factory:
            # 空军工厂闲着又有钱：出空军混编，别让余额只变地面 T1。
            produce = 5
        elif not _aa_unit_count(own):
            # 一支防空兵都没有：先补对空坦克（scout），再回地面混编。
            produce = 6
        else:
            produce = 3
    # An empty army with an idle factory is never "no production".  Match-29:
    # the army reached zero at t=352, the policy's production head answered 0
    # for the next 90 s, both land factories sat empty, funds cycled
    # 26 -> 600 -> 72 without buying a unit, and a single c_mammothTank walked
    # through the base at t=400.  The rich-idle override above needs 1200
    # credits; the tank only needs 350 and the army is what stops the bleed.
    # Extractor/builder saving is *not* allowed to veto this: the same match
    # spent every banked 700 on a home-pool rebuild next to the camping
    # mammoth, and each was destroyed in under a minute.  Only the AA rescue
    # still wins (a tank cannot shoot aircraft).  Two exceptions: a >=700
    # structure in flight while the extractor floor is still unmet, and the
    # zero-income bank itself.  Match-35 t=432: the balance sat at 695 with
    # zero extractors and a free pool; the rescue trained a 600-credit mechGun
    # (the mech factory's tank fallback) and the rebuild never happened - the
    # bot died with zero income at t=527.  A tank cannot pay for the site.
    if (produce == 0 and idle_factory and not _combat_units(own)
            and credits >= _TANK_PRICE
            and not banking and not saving_for_aa
            and not income_bank_active and not opening_army_hold
            and not (floor_build_pending
                     and _extractor_count(own) < MIN_EXTRACTORS)):
        produce = 1
    # 门口真压过来了就停止攒经济：有闲厂、钱够一辆坦克就先出兵自保。
    # （match-4/5 塔少兵少，被 49 个兵推平；用户战略里“家门口有敌人
    # 立即恢复产兵”正是这一条的例外。）
    if (produce == 0 and home_threat and idle_factory
            and credits >= _TANK_PRICE and not saving_for_aa):
        produce = 1
    if produce == 1 and _artillery_starved(own):
        # Tank-heavy army: the policy keeps answering "train tank" while the
        # AI's ranged hulls out-trade the tank blob.  Swap this order to
        # artillery until the 1:2 ratio is restored (see _ARTILLERY_PER_TANK).
        produce = 2
    # 兵种比例：地面占比超限时，本轮产线先补空/海/高级兵；后期/富局门槛更高。
    produce = _composition_balance(
        produce, own, enemies, air_threat=air_threat,
        game_s=game_s, income=_income_estimate(own))
    # Shared spending state for every production call in this decision: the
    # game charges unit prices in command order, so unaffordable orders fall
    # off silently (see _train_commands).  ``chosen`` keeps the mech fallback
    # from ordering the same hull twice when two branches run.  A structure
    # still being funded keeps its price out of the budget: match-35 t=468
    # emitted build extractorT1 at 900 funds and the AA branch spent 900 on a
    # mechMissile in the same decision, so the builder arrived with nothing
    # and the site was refused.  A builder order emitted this decision is
    # charged too (500 leaves 200 of a 700 site).
    # 用户战略：把一部分余额留给建筑升级/新建筑/高级兵种，不全部变成部队。
    economy_goal = 0.0
    # 只有确实有可落地的矿位才攒采矿器；矿全被拆后近处矿位可能需要护卫，
    # 干等只会把 30% 余额锁死——那时改攒制造器。
    if (_extractor_count(own) < MIN_EXTRACTORS
            and free_extractor_sites(obs, map_data,
                                     blocked_cells=reserved)):
        economy_goal = _BUILD_PRICES["extractor"]
    elif _fabricator_missing(own, pending_kinds):
        economy_goal = _BUILD_PRICES["fabricator"]
    else:
        defence_upgrade = _upgrade_cost("turret", own)
        if defence_upgrade is not None:
            economy_goal = max(defence_upgrade, _DEFENCE_UPGRADE_FLOOR)
        # 工厂升级与下一步收入升级同样要从产线嘴边留钱。
        if factory_upgrade_cost is not None:
            economy_goal = max(economy_goal, float(factory_upgrade_cost))
        if income_upgrade_cost is not None:
            economy_goal = max(economy_goal, float(income_upgrade_cost))
    treasury = (min(raw_credits * _TREASURY_FRACTION, economy_goal)
                if (economy_goal and defence_ready and _combat_units(own)
                    and not aa_short)  # 防空缺口优先，别把钱锁进经济目标
                else 0.0)
    # 本决策已经计划落地的升级价格从产线预算里先扣掉（升级点击先于
    # 训练命令执行），否则同一决策的训练单会把升级钱花掉。
    upgrade_charge = sum(
        float(command.get("cost") or 0.0)
        for command in planned if command.get("kind") == "upgrade")
    train_budget = [max(0.0, raw_credits
                        - (structure_build_price if floor_build_pending else 0.0)
                        - upgrade_charge - builder_charge - treasury)]
    train_chosen: set[tuple[int, str]] = set()
    # 引擎每队 1000 个机动单位硬上限；产线在满员后静默失效。地面兵停在
    # 900，始终给空军/海军留 100 个槽位（孤岛残敌只能靠空军清）。
    mobile_count = sum(
        1 for unit in own if not getattr(unit, "building", False))
    # 隔水清剿时把地面兵压到更低，腾出槽位让空军一波波成型。
    ground_cap = (_MOBILE_WATER_GROUND_CAP if _water_attack_active(game_s)
                  else _MOBILE_SOFT_CAP)
    ground_room = mobile_count < ground_cap
    spawn_room = mobile_count < _MOBILE_SOFT_CAP + 95
    if game_s - float(_CAP_DEBUG.get("s", -1e9)) >= 2000.0:
        _CAP_DEBUG["s"] = game_s
        print(f"cap t={game_s:.0f} own={len(own)} mobile={mobile_count} "
              f"ground_room={ground_room}", flush=True)
    # The mech factory is last in command order (highest unit id), so the land
    # factories spent the shared budget before its turn and match-34's factory
    # 1488 never produced.  While a mech vote is recent it takes the first
    # claim on the balance; the ground mix spends what is left.
    if (mech_hull_wanted and not saving_for_aa and not saving_for_extractor
            and not saving_for_builder and not saving_for_request
            and not floor_build_pending and not saving_for_mech
            and not saving_for_mech_unit and not banking
            and not saving_for_fabricator
            and not bank_freeze
            and ground_room
            and _combat_units(own)):
        planned.extend(_mech_production(own, budget=train_budget,
                                        chosen=train_chosen,
                                        air_threat=air_threat,
                                        enemy_air=enemy_air))
    if produce in (1, 2) and ground_room:
        unit_class = "tank" if produce == 1 else "artillery"
        planned.extend(_ground_train_commands(
            own, game_s, credits, unit_class, air_threat, enemy_air,
            train_budget, train_chosen, enemies=enemies))
    elif produce == 5:
        # Coordinated composition (real players do this): air from the air
        # factory and ground from the land factories in the same decision.
        if spawn_room:
            planned.extend(_air_train_commands(
                own, train_budget, train_chosen, air_threat, enemy_air,
                len(_combat_units(enemies)), game_s,
                enemy_aa=_aa_structure_count(enemies)))
        if ground_room:
            planned.extend(_ground_train_commands(
                own, game_s, credits, "tank", air_threat, enemy_air,
                train_budget, train_chosen, enemies=enemies))
    elif produce == 6 and ground_room:
        # The scout is the cheap air-defence hull (700 credits, can shoot air)
        # but it is the most expensive land-factory unit and the policy picks
        # it constantly on an empty map with no air in sight (show15-r30: 97
        # decisions at 70-1400 funds, 25 scouts trained for 17.5k credits while
        # the army stayed at 4 tanks).  With no air threat and a real ground
        # army wanted, train the 350-credit tank instead; keep the scout only
        # when air is actually visible or the economy is rich enough to afford
        # the extra cost.
        scout_ok = air_threat or credits >= _SCOUT_RICH_FUNDS
        planned.extend(_train_commands("scout" if scout_ok else "tank", own,
                                       air_threat=air_threat,
                                       enemy_air=enemy_air,
                                       budget=train_budget,
                                       chosen=train_chosen))
    elif produce in (7, 8, 9, 10, 11) and (
            ground_room or (produce == 11
                            and _water_attack_active(game_s))):
        # T2/T3/mech votes.  Without a factory that can build the class these
        # used to emit *nothing*: in match-31 the head voted mech 36 times and
        # laser_tank 6 times in 160 s and not one unit came out.  Fall back to
        # the ground mix so an ambitious head never idles the factories.
        # 实验兵不受地面软上限约束（隔水清剿时地面兵早停在 900/700），
        # 只受 1000 硬上限约束。
        if produce == 11:
            trains = _experimental_train_commands(
                own, train_budget, train_chosen,
                water=_water_attack_active(game_s))
        else:
            trains = _train_commands(PRODUCE_NAMES[produce], own,
                                     air_threat=air_threat,
                                     enemy_air=enemy_air, budget=train_budget,
                                     chosen=train_chosen)
        if not trains:
            trains = _ground_train_commands(
                own, game_s, credits, "tank", air_threat, enemy_air,
                train_budget, train_chosen, enemies=enemies)
        planned.extend(trains)
    elif produce in (3, 4) and ground_room:
        # Attack/defend must not stop production.  Measured in 1v1zd: a threat
        # near the forward extractor pinned the macro on army=4 from 110 s to
        # 150 s, three factories sat empty and 2.6k credits piled up while the
        # AI's army grew from 11 to 29.  The movement order below still runs;
        # this only keeps spending the income on the same ground mix.
        choice = _production_choice(own)
        trains = _ground_train_commands(
            own, game_s, credits, choice, air_threat, enemy_air,
            train_budget, train_chosen, enemies=enemies)
        planned.extend(trains)
    already_ordering_aa = any(
        command.get("kind") == "train"
        and command.get("unit_type") in _AA_UNIT_TYPES
        for command in planned)
    if aa_short and spawn_room and not saving_for_aa and not already_ordering_aa:
        # Also fires on produce==0 decisions: with the whole screen short and
        # air in sight the factories must keep the screen growing even when
        # the head wants "no production" (match-34: 404 of 749 decisions after
        # t=410 answered 0 while aircraft shredded the tank blob).
        planned.extend(_aa_production(own, budget=train_budget,
                                      chosen=train_chosen))
    # 用户要求（2026-12-01）：所有生产设施在合适时期都要出货。政策投 0
    # 或只投了别的类别时，空闲的空军/机械/高级工厂仍按阵容混编补兵；只花
    # 可支配预算，攒钱/建厂阶段不动。已在本决策出过兵的同编号工厂跳过，
    # 避免同一条产线被两个分支重复下单。
    bank_freeze = any((
        saving_for_aa, saving_for_extractor, saving_for_builder,
        saving_for_request, saving_for_mech, saving_for_mech_unit,
        saving_for_fabricator, saving_for_factory_upgrade,
        opening_army_hold, economy_investing, mech_upgrade_banking,
        fabricator_bank_active,
    ))
    # 中后期余额长期停在攒制造器/升级的区间、工厂全空转时，兵力会被对手
    # 越拉越开（本局 3 兵 vs 79 兵）。兵力见底时攒钱让位于产兵；开局经济
    # 阶段（240s 前）不覆盖，仍按经济优先。
    emergency_production = bool(
        game_s >= _ECONOMY_OPENING_UNTIL_S
        and len(_combat_units(own)) < 6
        and not saving_for_aa and not floor_build_pending)
    # 实时动态：收入撑得起时，攒钱目标让位给产兵（避免整局冻结）——
    # 但升级/制造器的攒钱窗口不能被这条覆盖：本局收入 27~35/s、兵力
    # 一直低于底线，affordable_production 整局为真，产业把钱花光，
    # 机械厂 4000 和制造器 2200 永远攒不到。窗口本身有 30 秒放行
    # （_bank_allowed），不会把产线永久冻死。
    army_floor = _adaptive_army_floor(
        game_s, _income_estimate(own), len(_combat_units(enemies)))
    affordable_production = bool(
        game_s >= _ECONOMY_OPENING_UNTIL_S
        and not floor_build_pending
        and not saving_for_aa
        and not saving_for_extractor and not saving_for_builder
        and not bank_freeze
        and _income_estimate(own) >= 8.0
        and len(_combat_units(own)) < army_floor)
    # 兵力低于底线时，制造器/升级的攒钱窗口也必须让位：match-35 整局
    # fab_bank=True，收入 54/s 却停在 21~31 个兵，被 AI 的 128 个兵推平。
    # 防空/矿位/建造者的救急攒钱仍然优先。
    floor_production = bool(
        game_s >= _ECONOMY_OPENING_UNTIL_S
        and not floor_build_pending
        and not saving_for_aa
        and not saving_for_extractor and not saving_for_builder
        and not opening_army_hold
        # 经济投资也不能把兵力压到地板的一半以下：match-45 在 t=1500 有
        # 13 座建筑却只有 7 个兵，被 AI 小股部队逐个拆光。
        and (not economy_investing
             or len(_combat_units(own)) * 2 < army_floor)
        and _income_estimate(own) >= 8.0
        and len(_combat_units(own)) < army_floor)
    # 家门口的成建制进攻：无论正在攒什么，产线都不能停。match-18/19 都是
    # t≈1000-2000 被 130+ 中立虫群和 AI 兵团同时压家，攒钱/升级窗口把
    # 产兵冻住，工厂被打光后彻底补不出兵。
    enemy_near_home = 0
    if centre is not None:
        enemy_near_home = sum(
            1 for unit in _combat_units(enemies)
            if getattr(unit, "point", None) is not None
            and (float(unit.point.x) - centre.point.x) ** 2
            + (float(unit.point.y) - centre.point.y) ** 2 <= 50.0 ** 2)
    rush_production = bool(
        enemy_near_home >= 6
        and len(_combat_units(own)) < 2 * enemy_near_home + 6)
    # 引擎每队 1000 个机动单位封顶；满员后训练被静默拒绝（回执永远
    # unconfirmed、队列全空），连空军都补不出来。show64-r85 match-10 用
    # 1000 个地面兵填满槽位，结果对隔水孤岛上的 9 座残敌建筑彻底无解。
    # 自设软上限，始终留约 100 个槽位给空军/海军。
    if (spawn_room
            and ((not banking and not eco_hold and not floor_build_pending
                  and not bank_freeze)
                 or emergency_production or affordable_production
                 or floor_production or rush_production)):
        used_factories = {
            int(command.get("factory", -1)) for command in planned
            if command.get("kind") == "train"
        }

        def _free_factories():
            return [
                unit for unit in own
                if not (getattr(unit, "building", False)
                        and int(getattr(unit, "unit_id", -1)) in used_factories)
            ]

        def _absorb(commands):
            # 本次新下的单立即登记，避免同一座工厂在一条决策里被两个分支
            # 各下一单（review: 空军/机械/高级工厂共用 free_own 曾重复下单）。
            planned.extend(commands)
            used_factories.update(
                int(command.get("factory", -1)) for command in commands
                if command.get("kind") == "train")

        free_own = _free_factories()
        if _idle_factory_present(free_own, "airfactory"):
            _absorb(_air_train_commands(
                free_own, train_budget, train_chosen, air_threat, enemy_air,
                len(_combat_units(enemies)), game_s,
                enemy_aa=_aa_structure_count(enemies)))
        free_own = _free_factories()
        # 高级（T2+）产线先于 T1 机甲：同一条决策里预算有限时，先保证
        # 二级混编，剩下的钱再补 mechGun（此前 mech 先手吃光预算，整局
        # 只有 T1 机甲）。
        if ground_room and (_upgraded_factory_present(free_own)
                or any(getattr(unit, "building", False)
                       and _has_advanced_actions(unit) for unit in free_own)):
            _absorb(_advanced_train_commands(
                free_own, train_budget, train_chosen,
                counter=_counter_groups(enemies, own)))
        free_own = _free_factories()
        if ground_room and _idle_factory_present(free_own, "mechfactory"):
            _absorb(_mech_production(
                free_own, budget=train_budget, chosen=train_chosen,
                air_threat=air_threat, enemy_air=enemy_air))
        free_own = _free_factories()
        if _idle_factory_present(free_own, "seafactory"):
            _absorb(_sea_train_commands(
                free_own, train_budget, train_chosen,
                water_threat=_enemy_water_count(enemies),
                air_threat=air_threat))
        free_own = _free_factories()
        idle_land = [
            unit for unit in free_own
            if getattr(unit, "building", False)
            and "landfactory" in str(getattr(unit, "type", "")).lower()
            and float(getattr(unit, "progress", 1.0)) >= 1.0
            and not (getattr(unit, "production_queue", ()) or ())
        ]
        if (ground_room and idle_land
                and not any(c.get("kind") == "train" for c in planned)):
            # 高级厂在预算不够买 T2 时也别空转：退回 T1 地面混编，保住兵力
            # （本局末段只剩 2 个兵、余额 800、advanced 因为 heavyTank 800
            # 买不起而整线停摆）。
            _absorb(_train_commands(
                _production_choice(own), idle_land, air_threat=air_threat,
                enemy_air=enemy_air, budget=train_budget,
                chosen=train_chosen))
        free_own = _free_factories()
        if _idle_factory_present(free_own, _EXPERIMENTAL_FACTORY_NEEDLE):
            # 实验工厂不能只当摆设：其他产线花完预算后，用剩下的钱出实验兵。
            _absorb(_experimental_train_commands(
                free_own, train_budget, train_chosen,
                water=_water_attack_active(game_s)))
    creep = _creep_target(enemies, own)
    creep_army = len(_combat_units(own)) >= _CREEP_MIN_ARMY
    # Siege on our own structures outranks the stance.  The AI's artillery
    # outranges every building (14.5 cells vs 8.25 for a turret), so it parks
    # just outside the turret line and kills extractors one by one.  Measured
    # in match-28: two c_artillery at (71,69)/(72,68) shelled the home
    # extractor from t=270 to t=310 and destroyed it; the head voted
    # 0/1/2/5/6 through that window, so *no* movement branch ran and four
    # tanks plus an artillery stood at the command centre 14 cells away.  The
    # ``_engage_target`` rule inside the defend branch exists for exactly this
    # but only fires on army=4.  A unit shelling a building of ours is the one
    # target the army must always answer.
    # 开图：还没看到敌方建筑时，固定一个侦察持续探索。先于军团走位下发，
    # 避免下一段军团指令每轮把它拽回来（_deconflict_moves 保留先到的单）。
    planned.extend(_recon_commands(own, enemies, game_s))
    siege = _siege_target(own, enemies) if len(_combat_units(own)) >= 3 else None
    if siege is not None:
        # Charge, do not kite: ``_kite_commands`` would make every tank that
        # is already inside the artillery's 14.5-cell reach step back out of
        # it, which parks the army at 16.5 cells forever - the artillery
        # outranges the tank by 8 cells, so only a charge ever closes.  Our
        # own artillery still holds a few cells behind the target.
        centre = _own_command_center(own)
        rear = _rear_point(siege, centre) if centre is not None else None
        planned.extend(_movement_commands(own, siege, artillery_to=rear))
    elif _overwhelming_push(own, enemies, army, defence_ready):
        # 编制票（0/1/2/5/6）本来不移动军团；但兵力绝对占优时整局站在家里
        # 永远清不掉残敌。1000 单位打 50 时直接压上，按清剿/敌基地推进。
        push = _cleanup_target(enemies, own)
        scope = _FRONT_STATE.get("units") or enemies
        buildings = [unit for unit in scope if getattr(unit, "building", False)]
        centre = _own_command_center(own)
        raid = _attack_target(enemies, enemy_hint)
        march = _enemy_base_guess(own, map_data)
        if push is not None:
            target = push[0]
        elif buildings:
            target = raid
        elif (raid is not None and centre is not None
              and (raid[0] - centre.point.x) ** 2
              + (raid[1] - centre.point.y) ** 2 <= 35 ** 2):
            # 游兵就在家门口：顺手清掉，别让它们拆采集器。
            target = raid
        else:
            # 最后看到的敌方位置比镜像猜测更靠谱（镜像可能正好在对角，
            # 军团在两头来回跑：show64-r84 match-9）。
            target = raid or march
        if target is not None and _target_on_water(_MAP_STATE.get("rows"), target):
            # 水面扫荡点只适合空军/海军；陆军主力压向敌方基地，别在岸边等。
            target = raid or march
        if target is not None:
            if game_s - float(_CLEANUP_STATE.get("dbg_s", -1e9)) >= 500.0:
                _CLEANUP_STATE["dbg_s"] = game_s
                print(f"push t={game_s:.0f} target={target} sweep={push is not None} "
                      f"ours={len(_combat_units(own))} theirs={len(_combat_units(enemies))} "
                      f"cleanup={_cleanup_active(enemies)}", flush=True)
            planned.extend(_movement_commands(own, target, enemies=enemies,
                                              avoid_air=True))
    elif army == 3 and siege is None:
        target = _attack_target(enemies, enemy_hint)
        # Critical mass before a far attack.  The policy calls army=3 from the
        # first tank, so a lone 210-hp tank marched 30+ cells to the contested
        # mid pool and died before the next one spawned (show13-r28: 60 tanks
        # trained, 2 alive at 140 s, a single-file trickle into the AI's army).
        # Real players gather first.  Below ``_CREEP_MIN_ARMY`` hold near the
        # base/turret line and let production build the wave; the turrets trade
        # meanwhile.  A target already inside our own half is close enough to
        # take with a small force, so only far targets wait.
        centre = _own_command_center(own)
        enemy_air = any(getattr(u, "domain", "") == "air" for u in enemies)
        own_army = len(_combat_units(own))
        enemy_army = len(_combat_units(enemies))
        # 用户反馈（2026-12-01）：打不出去就先屯兵，不要一波一波地送。
        # 远离基地的目标要等数量优势（己方 >= 敌方可见 + 3，且至少
        # _CREEP_MIN_ARMY）再打；不够就在防御点集结，让生产、塔和修复湾
        # 把兵力滚起来。敌人隐藏时按下限判断，不耽误清图。
        # 用户反馈（2026-12-01）：兵一直往前冲，屯兵被削弱了。远端目标按
        # 时间攒波：8 兵起，每 10 分钟 +4，封顶 26；看见敌人时还要多 3 个。
        # 远程进攻的最低兵力随对局长大：AI 中期能堆到 80~130 个兵，
        # 旧上限 26 等于把刚出厂的兵逐个送进它的兵团。封顶 60，与
        # _adaptive_army_floor 同步，防御战里先攒出真正的波次。
        march_floor = min(60, 8 + 6 * int(game_s // 600))
        can_commit = own_army >= max(march_floor, enemy_army + 3)
        outnumbered = (enemy_army >= 6
                       and enemy_army >= 2 * max(1, own_army))
        # Strategic march.  With no enemy *building* in sight ``_attack_target``
        # returns the centroid of the visible raiders - the AI's units near our
        # own base - so "attack" shuffles a dozen cells from home and never
        # reaches the enemy: in show28-r43 (match-25) only 6 of 1524 move
        # orders came within 50 cells of the enemy base and the closest was 48.
        # A bot that never marches cannot win by elimination.  With a real army,
        # no visible enemy base and no local blob that outnumbers us, march on
        # the mirrored enemy base instead.  Air/outnumber hold-back still
        # applies below, so a wave is not fed into the AI's gunships.
        if (centre is not None and can_commit and not outnumbered
                and defence_ready
                and not any(getattr(u, "building", False) for u in enemies)):
            march = _enemy_base_guess(own, map_data)
            if march is not None:
                target = march
        # 用户反馈（2026-12-01）：敌方基地被推平后部队不能在原基地处反复
        # 集结。残局改用清剿目标（可见敌人中点，或按时间轮换的扫荡点）。
        cleanup = _cleanup_target(enemies, own)
        cleanup_mode = cleanup is not None
        if cleanup_mode:
            target = cleanup[0]
        far = True
        if target is not None and centre is not None:
            span = ((target[0] - centre.point.x) ** 2
                    + (target[1] - centre.point.y) ** 2)
            far = span > (_CREEP_CELLS ** 2)
        # Even with critical mass, a pure ground wave that charges a far
        # target into air units and outranging artillery is fed to it.  In
        # show17-r32 the army peaked at 7 tanks + 2 scouts at 180 s, then
        # army=3 sent all of it to the 39-cell pool where two c_artillery
        # (reach 290 vs a tank's 130) and gunships killed every tank by 250 s
        # and the bot never rebuilt an army.  When the visible enemy has air
        # we cannot shoot, or a 2:1 blob, hold at the defence line (AA cover /
        # turret line) and let production and static defence trade instead.
        # Air only forces a retreat while the screen is too thin to answer it:
        # once the army carries one AA hull per visible aircraft (the scouts
        # ``_train_commands`` keeps producing) the wave fights through instead
        # of yo-yoing home every time a single aircraft is spotted.  In
        # show29-r44 (match-26) the strategic march was ordered to the enemy
        # base but the centroid bounced 35<->89 cells because any air contact
        # flipped this flag.
        # 用户反馈（2026-12-01）：坦克不该为了打不到的空军整队后撤。
        # 对数日志 show45-r60：73% 的接敌移动是后撤，g984→1014 的 21 辆
        # 坦克死在 70 格回撤路上；g2200 有 48 个单位，只因 2 架飞机就
        # 撤了 43 个。现在只有“完全没有对空手段（无 AA 兵且无 AA 塔）
        # 且敌机成群（>=3）”才整队避战；零星飞机交给随军 AA 和塔。
        air_unanswered = bool(
            enemy_air
            and _aa_unit_count(own) == 0
            and _aa_structure_count(own) == 0
            and _enemy_air_count(enemies) >= 3)
        # 用户战略：防御设施没成型前不出远门（先保护好自己再进攻）。
        # 清剿模式下不再因 air_unanswered 整队 hold_back（残局必须主动清），
        # 但 2:1 地面劣势仍可后撤。
        # 劣势或防线没成型时，即使在自家半场也先回防御点集结，不要零散
        # 送兵；射程外的空军和“打不出去”的兵量只在远端目标时后撤。
        overwhelming = (own_army >= 200
                        and own_army >= 5 * enemy_army + 40)
        hold_back = ((outnumbered or (not defence_ready and not overwhelming)
                      or (far and (air_unanswered or not can_commit)))
                     and centre is not None
                     and not (cleanup_mode and not outnumbered))
        if cleanup_mode and not hold_back:
            # 残局主动清剿：可见敌人中点或轮换扫荡点，不原地集结。
            planned.extend(_kite_commands(own, enemies, target))
        elif target is not None and not (far and not creep_army) and not hold_back:
            # Range-aware advance: outranged units step out of the enemy's
            # reach while everything else keeps pushing (see ``_kite_commands``).
            planned.extend(_kite_commands(own, enemies, target))
        elif hold_back:
            post = _defence_point(own, air_threat=enemy_air,
                                  fall_back=outnumbered)
            if post is not None:
                planned.extend(_movement_commands(own, post))
        elif creep is not None:
            # Not enough for a far push yet: clear a creep that is already
            # inside our half, or just sit on the defence line.
            planned.extend(_movement_commands(own, creep, enemies=enemies,
                                              avoid_air=True))
        elif centre is not None:
            planned.extend(_movement_commands(
                own, (int(centre.point.x), int(centre.point.y))))
    elif army == 4 and siege is None:
        centre = _own_command_center(own)
        if creep is not None and creep_army:
            # The forward building *is* the threat.  In 1v1zi the AI put a
            # land factory and an AA turret 20-30 cells from our base by
            # 135 s; the macro chose "defend", the army held the post, and
            # the forward factory killed both extractors and the builder.
            # Kill the building instead of guarding an empty choke.
            rear = _rear_point(creep, centre)
            planned.extend(_movement_commands(own, creep, artillery_to=rear))
        else:
            # 1v1zh: eight tanks died in 45 s holding open ground against a
            # blob twice their size.  With a visible 2:1 disadvantage, fall
            # back to the turret line and let the static defences trade.
            ours = len(_combat_units(own))
            outnumbered = (len(_combat_units(enemies)) >= 6
                           and len(_combat_units(enemies)) >= 2 * max(1, ours))
            # Air cover stays at home: 1v1zq (air factory visible at 75 s)
            # relaxed this to "three hover tanks carry their own cover" and
            # the army died at the forward post inside 25 s, exactly like
            # 1v1zh.  The pools are lost either way; the army need not be.
            # 用户战略：远矿被骚扰时防线前移到矿点（不是蹲虚空）。
            pool_raider = (_extractor_raider(own, enemies)
                           if not outnumbered else None)
            post = (pool_raider if pool_raider is not None
                    else _defence_point(own, air_threat=air_threat,
                                        fall_back=outnumbered))
            if post is not None:
                # The AI takes the contested pools and immediately puts its
                # own extractors on them, a few cells from our post.  Killing
                # that building is the only economic damage available to us
                # (its base is 100+ cells away); pass over defensive
                # buildings, attacking a turret with this army loses.
                target = post
                raid = _enemy_economy_near(post, enemies, _POST_RAID_CELLS)
                if raid is not None and creep_army and not outnumbered:
                    # Not while a bigger army is on the field: that trade
                    # happens in the open and is exactly how the tanks died.
                    target = raid
                far_site = _far_build_site(planned, own, pending_cells)
                if (far_site is not None and not outnumbered and not air_threat
                        and creep_army):
                    # A builder is walking to a site 30+ cells out; the army
                    # held the previous post a few cells short and the builder
                    # died alone every time (1v1zo, the 55-cell pool three
                    # times in a row).  Trade at the new site instead - but
                    # only with a real army: in 1v1zq three 150-hp hover tanks
                    # walked 25 cells out to cover a builder and were chased
                    # home and killed.  Under six units (``_CREEP_MIN_ARMY``)
                    # the far builder is on its own anyway.
                    target = far_site
                engage = _engage_target(post, enemies)
                if engage is not None and not outnumbered:
                    # A ground unit is close and the AI shoots our buildings
                    # from just outside the army's range (1v1zo: two artillery
                    # at 18 cells shelled the home extractor to zero at 313 s
                    # while 14 units stood at the post).  Walk at it; a moving
                    # army keeps its own artillery inside 14.5 cells.
                    target = engage
                # Artillery outranges every ground unit (290 world units vs
                # 130 for a tank) but is fragile: holding it a few cells
                # behind the target keeps it alive.  In 1v1zf five artillery
                # died at the choke while the tanks survived, and the AI's
                # push was then unopposed.
                rear = _rear_point(target, centre)
                planned.extend(_movement_commands(own, target, artillery_to=rear))

    if (creep is not None and army not in (3, 4) and creep_army
            and siege is None):
        # A real AI creeps a forward factory/turret complex up to the base;
        # measured in 1v1u it had a landFactory 20-30 cells out from 140 s and
        # used it to kill both extractors.  The sim has no forward bases, so
        # the policy never reacts; spend the idle army on the creep while it is
        # still small and inside our turret cover.
        planned.extend(_movement_commands(own, creep))
    elif army not in (3, 4) and siege is None and creep is None:
        # Ground raider inside our half, no building and no siege: the same
        # blind spot as the siege rule, one step closer in.  Match-30: a lone
        # plasmaTank sat at (79,72), 11 cells from the command centre, from
        # t=249; the head voted 0/1/2/5/6, the creep rule above needs an enemy
        # *building*, and the 12-unit army received its last move order at
        # t=249 and stood at (89,85) while the plasmaTank killed the home
        # extractor at t=325 and the army was then picked apart.
        raider = _home_raider(own, enemies)
        if raider is not None:
            centre = _own_command_center(own)
            rear = _rear_point(raider, centre) if centre is not None else None
            planned.extend(_movement_commands(own, raider, artillery_to=rear))
        else:
            # 远矿（>22 格）被骚扰时 _home_raider 看不见：任何矿 16 格内
            # 有敌军，军队必须去救，否则远矿一座座被拆、收入桩断掉。
            pool_raider = (_extractor_raider(own, enemies)
                           if len(_combat_units(own)) >= 2 else None)
            if pool_raider is not None:
                centre = _own_command_center(own)
                rear = (_rear_point(pool_raider, centre)
                        if centre is not None else None)
                planned.extend(_movement_commands(own, pool_raider,
                                                  artillery_to=rear))
            elif len(_combat_units(own)) >= _FAR_POOL_ESCORT_ARMY:
                # 用户要求（2026-12-01）：远矿要有人护送，军队不能永远蹲家。
                # show49 全期军队在基地发呆，40 格外的矿池没人去，收入死在 1 座矿。
                # show60 反向教训：整支军队被拉到 40 格外的中场矿池，撞上
                # 对方更大的兵团（home_threat 为假时也照拉），42 个兵在
                # 1100 秒里只剩 6 个。只派一支小队去占位，主力留在防线。
                escort = _far_pool_escort_target(own, enemies, map_data, reserved)
                if escort is not None:
                    planned.extend(_escort_commands(own, escort,
                                                    _FAR_POOL_ESCORT))

    if need_aa_turret:
        # Air only gets the policy's turret build when it happens to pick
        # econ=3; otherwise enemy gunships spent minutes killing tanks while
        # nothing could shoot back (observed: one helicopter parked over the
        # army from 240 s to 340 s).  Put up one AA turret whenever air is
        # visible and the base has none.
        # Zero income outranks the AA screen: a 600-credit tower would take
        # the extractor's 700 and restart the bank from scratch, so hold it
        # while the income floor is unmet (match-35 t=468 ordered (83,80)
        # with 500 credits on the way to a zero-income defeat).
        ordering_aa_turret = any(
            command.get("kind") == "build"
            and "antiair" in str(command.get("building", "")).lower()
            for command in planned)
        idle = _idle_builders(builders, busy_builders)
        # The tower is 600 credits charged when the builder places it, after
        # the builder train (immediate charge) and any planned site prices.
        # t=487 planned a 500 builder + 700 factory + 600 tower on 700 funds.
        planned_build_price = sum(
            (_structure_price(command.get("building")) or 0.0)
            for command in planned if command.get("kind") == "build")
        aa_credits = max(0.0, credits - builder_charge - planned_build_price)
        if (not ordering_aa_turret and idle and not income_bank_active
                and not eco_hold
                and not any(command.get("kind") == "build"
                            and "extractor" in str(command.get("building", "")).lower()
                            for command in planned)):
            command = _build_command("turret", own, enemies, map_data,
                                     air_threat=True,
                                     allowed_builders=idle,
                                     blocked_cells=reserved,
                                     credits=aa_credits)
            if command is not None:
                planned.append(command)

    if home_threat and centre is not None:
        # 成建制压到家门口时政策投票的塔数往往不够（show64-r84 match-4/5：
        # t≈1000 对方 49 个兵、我方 2~4 座塔，基地被直接推平）。按可见
        # 兵力补塔，封顶 10；平时仍守用户定下的塔数上限。
        rush = sum(
            1 for unit in _combat_units(enemies)
            if getattr(unit, "point", None) is not None
            and (float(unit.point.x) - centre.point.x) ** 2
            + (float(unit.point.y) - centre.point.y) ** 2 <= 40.0 ** 2)
        ordering_turret = any(
            command.get("kind") == "build"
            and "turret" in str(command.get("building", "")).lower()
            for command in planned)
        idle = _idle_builders(builders, busy_builders)
        planned_build_price = sum(
            (_structure_price(command.get("building")) or 0.0)
            for command in planned if command.get("kind") == "build")
        rush_credits = max(0.0, credits - builder_charge - planned_build_price)
        rush_cap = min(10, 4 + rush // 8)
        if (rush >= 4 and not ordering_turret and idle
                and _ground_turret_count(own) < rush_cap):
            command = _build_command("turret", own, enemies, map_data,
                                     allowed_builders=idle,
                                     blocked_cells=reserved,
                                     credits=rush_credits,
                                     turret_cap=rush_cap)
            if command is not None:
                planned.append(command)

    if not planned and raw_credits >= 800.0:
        # 实测诊断：有钱、有闲置建造者却没有任何动作时，打印卡住的闸门。
        # ``idle`` 只在上面部分分支里赋值，诊断不能假定它存在（否则
        # UnboundLocalError 会把整份计划变成空表）。
        idle_now = _idle_builders(builders, busy_builders)
        print(
            f"idle-diag t={game_s:.0f} funds={raw_credits:.0f} econ={econ} "
            f"army={army} def_ready={defence_ready} air={air_threat} "
            f"aa={_aa_structure_count(own)} combat={len(_combat_units(own))} "
            f"idle={len(idle_now)} pend={pending_kinds} banking={banking} "
            f"eco_hold={eco_hold} fab_bank={fabricator_bank_active} "
            f"inc={_income_estimate(own):.0f} floor={_adaptive_army_floor(game_s, _income_estimate(own), len(_combat_units(enemies)))} "
            f"save_aa={saving_for_aa} save_ext={saving_for_extractor} "
            f"save_bld={saving_for_builder} floor_pend={floor_build_pending} "
            f"start_hold={opening_army_hold} inv={economy_investing} "
            f"mech_bank={mech_upgrade_banking}",
            flush=True)
    try:
        planned.extend(_ferry_commands(
            own, map_data, game_s, busy_builder_ids=busy_builder_ids,
            enemies=enemies, credits=credits))
    except Exception:
        import traceback
        traceback.print_exc()
    repair = _repair_commands(own, enemies, game_s,
                              match_id=getattr(obs, "match_id", None))
    if repair:
        patients = {int(command["unit_ids"][0]) for command in repair
                    if command.get("kind") == "move"}
        planned = _strip_move_units(planned, patients)
        planned.extend(repair)
    planned = _chunk_oversize(_stabilize_move_orders(planned, own, game_s))
    return planned


_MAX_COMMAND_UNITS = 256


def _chunk_oversize(commands):
    """引擎拒绝超过 256 个 unit_ids 的单条命令（实测满编后全部被拒）。"""
    out = []
    for command in commands:
        ids = command.get("unit_ids") if isinstance(command, dict) else None
        if not isinstance(ids, (list, tuple)) or len(ids) <= _MAX_COMMAND_UNITS:
            out.append(command)
            continue
        for start in range(0, len(ids), _MAX_COMMAND_UNITS):
            out.append(dict(command,
                            unit_ids=list(ids[start:start + _MAX_COMMAND_UNITS])))
    return out


def _as_int(value) -> int:
    if type(value) is bool:
        return -1
    if type(value) is int:
        return value
    try:
        return int(value)
    except (TypeError, ValueError):
        return -1


# --------------------------------------------------------------------- build
def _builders(own) -> list[Any]:
    """Own mobile units that can place buildings (domain ``build``)."""
    return [
        unit for unit in own
        if not getattr(unit, "building", False)
        and getattr(unit, "domain", "") == "build"
    ]


def _extractor_count(own) -> int:
    """Own extractors of any tier (unfinished ones count: they are income)."""
    count = 0
    for unit in own:
        if not getattr(unit, "building", False):
            continue
        classified = _classify_building(getattr(unit, "type", ""))
        if classified is not None and classified[0] == "extractor":
            count += 1
    return count


def _structure_count(own, base: str) -> int:
    """Own finished or unfinished structures of one sim class."""
    count = 0
    for unit in own:
        if not getattr(unit, "building", False):
            continue
        classified = _classify_building(getattr(unit, "type", ""))
        if classified is not None and classified[0] == base:
            count += 1
    return count


def _named_structure_count(own, needle: str) -> int:
    """Own buildings whose type name contains ``needle`` (repair bay has no
    sim class)."""
    return sum(
        1 for unit in own
        if getattr(unit, "building", False)
        and needle in str(getattr(unit, "type", "")).lower())


def _structure_price(kind):
    """Credits the build order of this structure type costs, else ``None``.

    Used to keep the factories from spending the balance of an in-flight
    site: the game charges a structure when construction starts, which is
    10-20 s after the click, and unit production runs in between.
    """
    low = str(kind or "").lower()
    if not low:
        return None
    if "experimental" in low:
        return 11000.0
    if "fabricator" in low:
        return 2200.0
    if "extractor" in low:
        return 700.0
    if "mechfactory" in low or "airfactory" in low or "seafactory" in low:
        return 1000.0
    if "landfactory" in low or "factory" in low:
        return 700.0
    if "laserdefence" in low:
        return 1200.0
    turret_prices = {
        "c_turret_t1_lightning": 2200.0,
        "c_turret_t1_artillery": 1600.0,
        "c_turret_t2_gun": 1000.0,
        "c_turret_t2_flame": 700.0,
        "c_antiairturrett3": 11000.0,
        "antiairturretflak": 4000.0,
        "c_antiairturrett2": 1200.0,
    }
    if low in turret_prices:
        return turret_prices[low]
    if "antiair" in low:
        return 600.0
    if "turret" in low or "defence" in low:
        return 500.0
    if "repairbay" in low:
        return 1500.0
    if "outpost" in low:
        return 1500.0
    if "commandcenter" in low:
        return 3000.0
    return None


def _factory_count(own, base: str) -> int:
    """Own factories of one class (land/air/mech), finished or not."""
    needle = _FACTORY_NEEDLES[base]
    return sum(
        1 for unit in own
        if getattr(unit, "building", False)
        and needle in str(getattr(unit, "type", "")).lower())


# 实机观察（show45-r60 t≈2799）：landFactory 原地升级后类型名仍是
# ``landFactory``，但 action_details 多出 T2 兵种（missileTank/plasmaTank/
# heavyTank/c_laserTank/c_mammothTank 等）。只看类型名里的 t2 永远判不出
# 已升级工厂，高级兵种阶梯整局不启动。
_ADVANCED_HULLS = frozenset({
    "missiletank", "plasmatank", "heavytank", "heavyhovertank",
    "c_lasertank", "lasertank", "c_mammothtank", "mammothtank",
    "heavyartillery", "hovercraft", "combatengineer",
})


def _factory_is_advanced(unit) -> bool:
    """True when a factory already exposes advanced (T2+) production."""
    classified = _classify_building(getattr(unit, "type", ""))
    if (classified is not None and classified[0] in ("factory", "seafactory")
            and classified[1] >= 2):
        return True
    for detail in _details(unit):
        if not detail.get("produces_unit") or not _available(detail):
            continue
        target = (_target_type(detail) or "").lower()
        if target in _ADVANCED_HULLS:
            return True
    return False


# 空军工厂 T1 只开放 lightGunship/c_interceptor/c_helicopter；升级后
# 才出现这些高级机种（名字来自实机 airFactory 的完整可产列表）。
_ADVANCED_AIR_HULLS = frozenset({
    "amphibiousjet", "dropship", "gunship", "heavyinterceptor",
    "missileairship", "spydrone", "aabeamgunship", "bomber",
    "experimentalgunship", "experimentaldropship",
})


def _factory_class_of(unit) -> str:
    """land / air / mech / sea factory class from the type name."""
    low = str(getattr(unit, "type", "") or "").lower()
    if "airfactory" in low:
        return "airfactory"
    if "mechfactory" in low:
        return "mechfactory"
    if "seafactory" in low:
        return "seafactory"
    return "factory"


def _factory_class_advanced(unit, factory_class=None) -> bool:
    """Upgrade state of one factory, per class (air upgrades keep the name)."""
    cls = factory_class or _factory_class_of(unit)
    if cls == "airfactory":
        for detail in _details(unit):
            if not detail.get("produces_unit") or not _available(detail):
                continue
            if (_target_type(detail) or "").lower() in _ADVANCED_AIR_HULLS:
                return True
        return False
    return _factory_is_advanced(unit)


def _upgraded_factory_present(own) -> bool:
    """True when a finished T2+ factory can build the advanced hulls."""
    for unit in own:
        if not getattr(unit, "building", False):
            continue
        if float(getattr(unit, "progress", 1.0)) < 1.0:
            continue
        if _factory_is_advanced(unit):
            return True
    return False


def _idle_factory_present(own, needle: str) -> bool:
    """A finished factory of this class with an empty production queue."""
    for unit in own:
        if not getattr(unit, "building", False):
            continue
        if needle not in str(getattr(unit, "type", "")).lower():
            continue
        if float(getattr(unit, "progress", 1.0)) < 1.0:
            continue
        if len(getattr(unit, "production_queue", ()) or ()) == 0:
            return True
    return False


def _land_factory_missing(own, pending_kinds=()) -> bool:
    """No land factory built or on the way.

    The air factory only offers gunships/interceptors/helicopters; without a
    land factory the bot fields no tanks, artillery or plasma tanks at all and
    loses the ground war (show20-r35: airFactory-only, five gunships, defeat
    at 437 s).  The policy almost never re-requests a land factory after its
    first site is refused, so this is a structural floor like the extractor.
    """
    if _factory_count(own, "factory") > 0:
        return False
    needle = _FACTORY_NEEDLES["factory"]
    return not any(needle in str(kind).lower() for kind in pending_kinds or ())


def _fabricator_missing(own, pending_kinds=()) -> bool:
    """No resource maker (fabricator) built or on the way."""
    if _structure_count(own, "fabricator") > 0:
        return False
    return not any("fabricator" in str(kind).lower()
                   for kind in pending_kinds or ())


def _fabricator_count(own) -> int:
    """Own fabricators, finished or under construction."""
    return _structure_count(own, "fabricator")


def _fabricator_target(own, game_s) -> int:
    """制造器目标座数：按回本收益排，制造器是矿的补充不是主收入。

    实测数值（assets/units/fabricator/*.ini）：制造器 T1 2200 → 2
    credits/s，回本 ~1100 秒；矿 T2 升级只要 1400 → +4/s，回本 ~350 秒。
    旧公式每 4 分钟 +1（整局能到 6 座），把钱堆在回本最慢的建筑上。
    现在固定 1 座起步，只有收入已经很高（>=25/s 才有 2 座、>=45/s 才
    有 3 座）才扩容；多出来的钱优先升矿、升制造器自己（T2 880s）。
    """
    income = _income_estimate(own)
    target = 1
    if income >= 25.0:
        target += 1
    if income >= 45.0:
        target += 1
    # 先把已有制造器升到 T2（4400，+5/s，回本 ~880s），再补第二座
    # （2200，+2/s，回本 ~1100s）。
    if target > 1:
        kinds = {str(getattr(unit, "type", "") or "").lower()
                 for unit in own if getattr(unit, "building", False)}
        if not any("fabricatort2" in kind or "fabricatort3" in kind
                   for kind in kinds):
            target = 1
    return max(1, min(_FABRICATOR_MAX, target))


def _surplus_factory_choice(own, pending_kinds=()):
    """资源盈余时下一座该补的工厂：陆/空/机械按缺口轮转。

    用户战略（2026-12-01）：制造器多了、余额用不完就继续补工厂，
    根据局势自己造，而不是每家一座就收手。
    """
    land = _factory_count(own, "factory")
    air = _factory_count(own, "airfactory")
    mech = _factory_count(own, "mechfactory")
    land_cap = _dynamic_factory_cap("factory", own)
    air_cap = _dynamic_factory_cap("airfactory", own)
    mech_cap = _dynamic_factory_cap("mechfactory", own)
    order = []
    if air < air_cap and air <= land:
        order.append("airfactory")
    if land < land_cap and land <= mech:
        order.append("factory")
    if mech < mech_cap and mech < land + 1:
        order.append("mechfactory")
    if air < air_cap and air < land:
        order.append("airfactory")
    if land < land_cap:
        order.append("factory")
    for base in order:
        if _under_build_cap(base, own, pending_kinds):
            return base
    return None


def _dynamic_factory_cap(base, own) -> int:
    """工厂上限跟着矿走，而不是开局就允许 3 座机场。

    show56-r73（6 局全败）的账单：t≈240 只有 1 座矿（收入 ~25/s），却已经
    起了 3 座机场 + 机械厂 + 陆厂，钱全进了产能建筑，整局兵力 4~9 个。
    矿是收入的唯一乘数，多一座矿才配多一条产线：每 2 座矿 +1 陆厂/机场，
    每 3 座矿 +1 机械厂；收入很高（>=45/s）时才再给陆厂留一条。
    """
    static = int(_BUILD_CAPS.get(base, 0) or 0)
    if not static:
        return 0
    pools = _extractor_count(own)
    income = _income_estimate(own)
    if base == "factory":
        # show61：AI 在 t≈1000 已有 3~4 座陆工厂，我们只有 1~2 座，兵力
        # 永远差 2~4 倍。矿是收入的乘数，但产能也要跟上：起步多给一条线。
        return min(static, 2 + pools // 2 + int(income >= 45.0))
    if base == "airfactory":
        return min(static, 1 + pools // 2)
    if base == "mechfactory":
        return min(static, 1 + pools // 3)
    return static


def _under_build_cap(base, own, pending_kinds=()) -> bool:
    """False once that factory class reaches its teacher-like cap."""
    # 政策对防空塔/激光塔的投票会被这里收口：show51 投了 36% 的 econ=13，
    # 塔阵叠到 8 座防空，钱全砸进塔里。防空只保留 2 座下限 + 2 座机动余量。
    if base == "aaturret":
        return _aa_structure_count(own) < _AA_MIN_TOWERS + 2
    if base == "laserdefence":
        return _structure_count(own, "laserdefence") < _LASER_DEFENCE_CAP
    if base not in _BUILD_CAPS:
        return True
    cap = _dynamic_factory_cap(base, own)
    needle = _FACTORY_NEEDLES[base]
    count = _factory_count(own, base)
    count += sum(1 for kind in pending_kinds or ()
                 if needle in str(kind).lower())
    return count < cap


def _fallback_build(wanted, own, enemies, map_data, *, air_threat,
                    allowed_builders, blocked_cells, game_s=0.0,
                    allow_turret=True, credits=None):
    """Build a different structure when ``wanted`` cannot be placed.

    Keeps the economy moving when the map has no valid site for the macro
    choice (e.g. all nearby pools are taken).  Extractors are only tried while
    below the minimum, and factories/turrets stop at soft caps so a blocked
    site cannot become an endless production line of the same building.
    """
    # Turrets are deliberately not a fallback: measured in 1v1w, turning an
    # impossible extractor into six early turrets (3000 credits) left only six
    # units at 180 s, and the enemy's artillery outranges turrets anyway.  The
    # money is better spent on units through the normal train orders; turrets
    # still get built when the macro asks for econ=3.
    for base in ("extractor", "factory"):
        if base == wanted:
            continue
        if base == "extractor" and _extractor_count(own) >= MIN_EXTRACTORS:
            continue
        cap = _FALLBACK_CAPS.get(base)
        if cap is not None and _structure_count(own, base) >= cap:
            continue
        command = _build_command(base, own, enemies, map_data,
                                 air_threat=air_threat,
                                 allowed_builders=allowed_builders,
                                 blocked_cells=blocked_cells,
                                 credits=credits)
        if command is not None:
            return command
    # Late game the pools are gone and the factories are capped, which left the
    # builder idle in 1v1zf.  Static defence is the cheapest way to hold the
    # choke against the AI's ground blob; early turrets are still avoided
    # (1v1w: six 500-credit turrets at 180 s left only six units).
    # ``allow_turret`` is false while the macro is training units: builds are
    # submitted before train orders, so a 300-credit turret can take the
    # credits a unit needed (1v1zg: 843 credits and idle-ish factories at 233 s).
    if (allow_turret and game_s >= 200.0
            and _structure_count(own, "factory") >= 1
            and _ground_turret_count(own) < _ground_turret_cap(own)):
        return _build_command("turret", own, enemies, map_data,
                              air_threat=air_threat,
                              allowed_builders=allowed_builders,
                              blocked_cells=blocked_cells,
                              credits=credits)
    return None


def _idle_builders(builders, busy_ids=None) -> list[Any]:
    """Builders not already working on or walking to a site.

    ``action`` is the current order kind; a builder walking to a construction
    site shows ``move``, so ``busy_ids`` (from the runner's build watches)
    excludes the builders already committed to a pending site.
    """
    busy = {int(uid) for uid in (busy_ids or ())}
    return [
        unit for unit in builders
        if getattr(unit, "action", "idle") not in _BUSY_BUILDER_ACTIONS
        and int(getattr(unit, "unit_id", -1)) not in busy
    ]


def _structures(own, base: str):
    """Own structures of one sim class as (unit, point) pairs."""
    for unit in own:
        if not getattr(unit, "building", False):
            continue
        classified = _classify_building(getattr(unit, "type", ""))
        point = getattr(unit, "point", None)
        if classified is None or classified[0] != base or point is None:
            continue
        yield unit, point


def _turrets_within(point, own, cells: float) -> int:
    limit = cells * cells
    return sum(
        1 for _unit, turret in _structures(own, "turret")
        if (turret.x - point.x) ** 2 + (turret.y - point.y) ** 2 <= limit)


def _ground_turret_within(point, own, cells: float) -> bool:
    """True when a *ground* turret (not anti-air) stands within ``cells``.

    ``_turrets_within`` counts AA turrets too, but an AA turret cannot shoot
    ground raiders: in show22-r37 (match-19) the AA turret at (88,82) made the
    home extractor look "covered" while the AI's tanks walked past it and
    killed (83,77) at t=250, collapsing income to zero.  Ground coverage must
    be measured separately.
    """
    limit = cells * cells
    for unit, turret in _structures(own, "turret"):
        if "antiair" in str(getattr(unit, "type", "")).lower():
            continue
        if (turret.x - point.x) ** 2 + (turret.y - point.y) ** 2 <= limit:
            return True
    return False


def _nearest_extractor(centre, own, max_cells: float):
    """Nearest own extractor to the command centre (the income backbone)."""
    limit = max_cells * max_cells
    best = None
    for _unit, point in _structures(own, "extractor"):
        distance = (point.x - centre.point.x) ** 2 + (point.y - centre.point.y) ** 2
        if distance > limit:
            continue
        if best is None or distance < best[0]:
            best = (distance, point)
    return best[1] if best else None


def _uncovered_extractor(centre, own):
    """Farthest own extractor (12-60 cells out) with no turret within 6 cells.

    Picking the plain farthest extractor meant that once the 51-cell pool got
    its turret, the 39-cell choke was never covered (1v1ze lost both pools to
    the AI's first push at 106-118 s).
    """
    best = None
    for _unit, point in _structures(own, "extractor"):
        distance = math.hypot(point.x - centre.point.x,
                              point.y - centre.point.y)
        if not 12.0 < distance <= _COVERED_EXTRACTOR_CELLS * _expansion_scale(own):
            continue
        if _turrets_within(point, own, 6.0) > 0:
            continue
        if best is None or distance > best[0]:
            best = (distance, point)
    return best[1] if best else None


def _defence_point(own, air_threat=False, fall_back=False):
    """Where the home army should hold: the farthest forward own structure.

    The second Dire_Straight pool is 39 cells out and is the one the AI takes
    first (1v1x: destroyed our extractor there at 180 s while the whole army
    sat at the base).  Holding at the forward turret/extractor trades with
    turret cover instead of ceding the choke.

    Air changes the trade: AA towers are built at home, so an army at the
    forward pool fights outside the AA umbrella.  In 1v1zh the 240 s air wave
    wiped the tank army there while the base AA tower never fired.  Under air
    threat, hold at the nearest AA tower (or the command centre if there is
    none): the forward pool is lost either way, the army need not be.

    ``fall_back`` is the same idea for a ground blob: when the visible enemy
    army is at least twice ours, holding open ground at the forward pool just
    feeds units (1v1zh lost eight tanks in 45 s).  Fight at the turret line
    instead and let the turrets and artillery do the trading.
    """
    centre = _own_command_center(own)
    if centre is None:
        return None
    if air_threat:
        aa = [(math.hypot(point.x - centre.point.x, point.y - centre.point.y),
               (point.x, point.y))
              for unit, point in _structures(own, "turret")
              if "antiair" in getattr(unit, "type", "").lower()]
        if aa:
            return min(aa)[1]
        return (centre.point.x, centre.point.y)
    if fall_back:
        line = [(math.hypot(point.x - centre.point.x, point.y - centre.point.y),
                 (point.x, point.y))
                for _unit, point in _structures(own, "turret")]
        if line:
            return min(line)[1]
        return (centre.point.x, centre.point.y)
    for kind in ("turret", "extractor"):
        best = None
        for _unit, point in _structures(own, kind):
            distance = math.hypot(point.x - centre.point.x,
                                  point.y - centre.point.y)
            if distance > 20.0 and (best is None or distance > best[0]):
                best = (distance, (point.x, point.y))
        if best is not None:
            return best[1]
    return (centre.point.x, centre.point.y)


def _aa_structure_count(own) -> int:
    """Own anti-air turrets (the game names them ``c_antiAirTurret``)."""
    return sum(
        1 for unit in own
        if getattr(unit, "building", False)
        and "antiair" in getattr(unit, "type", "").lower()
    )


def _pending_aa_turret(pending_kinds) -> bool:
    """An anti-air tower site was already submitted and has not appeared yet."""
    return any("antiair" in str(kind).lower() for kind in pending_kinds)


def _pending_ground_turret(pending_kinds) -> bool:
    """A ground turret site was submitted and has not appeared yet."""
    return any("turret" in str(kind).lower() and "antiair" not in str(kind).lower()
               for kind in pending_kinds)


def _ground_turret_guards(point, own, centre, cells: float) -> bool:
    """A ground turret stands within ``cells`` on the enemy-facing side.

    Distance alone is not coverage: a turret on the *far* side of the pool
    cannot shoot the raiders that arrive from the base's front.  In
    show25-r40 (match-22) the correct NW turret at (81,75) was killed first,
    leaving the extractor (83,77) with turrets at (83,80)/(85,80)/(83,82) to
    its south-east; ``_ground_turret_within`` counted those as cover, so the
    floor never rebuilt the NW tower and the extractor died again at t=319.
    Coverage requires the turret's offset from the pool to point the same way
    as the pool's offset from the base (toward the enemy).
    """
    return _ground_turret_guard_count(point, own, centre, cells) > 0


def _ground_turret_guard_count(point, own, centre, cells: float) -> int:
    limit = cells * cells
    ox = point.x - centre.point.x
    oy = point.y - centre.point.y
    outward = math.hypot(ox, oy)
    count = 0
    for unit, turret in _structures(own, "turret"):
        if "antiair" in str(getattr(unit, "type", "")).lower():
            continue
        dx = turret.x - point.x
        dy = turret.y - point.y
        span = dx * dx + dy * dy
        if span > limit:
            continue
        if outward < 1e-6 or span < 1e-6:
            count += 1
            continue
        # Cosine between "pool -> turret" and "base -> pool" (the enemy
        # direction).  A turret behind the pool (cos ~ -1) cannot shoot the
        # raiders arriving from the front; the floor's own anchor sits toward
        # the enemy (cos ~ +1).  -0.5 (120 deg) tolerates footprint snapping.
        if (dx * ox + dy * oy) / (outward * math.sqrt(span)) >= -0.5:
            count += 1
    return count


def _enemy_direction(centre, enemies, width, height):
    """CC 指向敌方的单位向量：优先最近的可见敌军，否则用镜像基地猜测。"""
    cx, cy = float(centre.point.x), float(centre.point.y)
    best = None
    for unit in enemies or ():
        point = getattr(unit, "point", None)
        if point is None:
            continue
        dx, dy = float(point.x) - cx, float(point.y) - cy
        span = dx * dx + dy * dy
        if span > 1e-9 and (best is None or span < best[0]):
            best = (span, dx, dy)
    if best is not None:
        norm = math.sqrt(best[0])
        return best[1] / norm, best[2] / norm
    ex, ey = width - 1 - cx, height - 1 - cy
    dx, dy = ex - cx, ey - cy
    norm = math.hypot(dx, dy) or 1.0
    return dx / norm, dy / norm


def _front_building(centre, own, ux, uy):
    """最靠敌方一侧的己方建筑（不含塔）——塔要护的就是它。"""
    best = None
    for unit in own or ():
        if not getattr(unit, "building", False):
            continue
        if float(getattr(unit, "progress", 1.0)) < 1.0:
            # 半成品不当作"最暴露建筑"，否则塔会被拉去护一个还没建完的工地。
            continue
        if "turret" in str(getattr(unit, "type", "")).lower():
            continue
        point = getattr(unit, "point", None)
        if point is None:
            continue
        proj = ((float(point.x) - centre.point.x) * ux
                + (float(point.y) - centre.point.y) * uy)
        if best is None or proj > best[0]:
            best = (proj, point)
    return best[1] if best is not None else None


def _front_anchor_for(centre, own, ux, uy):
    """沿一个方向找塔位：最暴露建筑前方 2.5 格，否则基地前方。"""
    front = _front_building(centre, own, ux, uy)
    if front is not None:
        distance = math.hypot(front.x - centre.point.x,
                              front.y - centre.point.y)
        if (distance <= _EXTRACTOR_ESCORT_CELLS
                or _combat_near(front, own, _FAR_SITE_ESCORT_CELLS)):
            return (float(front.x) + ux * 2.5,
                    float(front.y) + uy * 2.5)
    return (centre.point.x + ux * _TURRET_LEAD_CELLS,
            centre.point.y + uy * _TURRET_LEAD_CELLS)


def _front_turret_anchor(centre, own, enemies, width, height):
    """塔位：前端建筑朝敌方向前 2~3 格，守住最暴露的那座建筑。

    用户反馈（2026-12-01）：塔不能蹲在后方矿位，要立在靠敌方的一侧，
    护住更接近敌方的建筑。前端建筑太远且无部队掩护时退回基地前方。
    """
    ux, uy = _enemy_direction(centre, enemies, width, height)
    return _front_anchor_for(centre, own, ux, uy), (ux, uy)


# 前线是二维的（用户反馈 2026-12-02）：只看最近敌人的单一方向时，敌人从
# 左右两侧包过来，侧翼永远分不到塔。这里把基地附近的敌人按 4 个角度扇区
# 聚类，每个受威胁方向都算前线；敌人的“最近基地半径”或“贴近己方建筑”
# 任一成立即算威胁，侧翼包抄也会触发。
_THREAT_FIELD_CELLS = 24.0
_THREAT_NEAR_BUILDING_CELLS = 12.0


def _threat_directions(centre, own, enemies):
    """返回基地周围受威胁方向的单位向量（按 90° 扇区去重）。"""
    cx, cy = float(centre.point.x), float(centre.point.y)
    building_points = [
        unit.point for unit in own or ()
        if getattr(unit, "building", False)
        and float(getattr(unit, "progress", 1.0)) >= 1.0
        and getattr(unit, "point", None) is not None
    ]
    near_base = _THREAT_FIELD_CELLS ** 2
    near_building = _THREAT_NEAR_BUILDING_CELLS ** 2
    sectors: dict[int, list[float]] = {}
    for unit in enemies or ():
        point = getattr(unit, "point", None)
        if point is None:
            continue
        dx, dy = float(point.x) - cx, float(point.y) - cy
        threat = dx * dx + dy * dy <= near_base or any(
            (float(point.x) - float(b.x)) ** 2
            + (float(point.y) - float(b.y)) ** 2 <= near_building
            for b in building_points)
        if not threat:
            continue
        span = math.hypot(dx, dy)
        if span <= 1e-9:
            continue
        sector = int((math.atan2(dy, dx) + math.pi) // (math.pi / 2.0)) % 4
        acc = sectors.setdefault(sector, [0.0, 0.0])
        acc[0] += dx / span
        acc[1] += dy / span
    directions = []
    for sector in sorted(sectors):
        sx, sy = sectors[sector]
        span = math.hypot(sx, sy) or 1.0
        directions.append((sx / span, sy / span))
    return directions


def _front_turret_anchors(centre, own, enemies, width, height):
    """主前线 + 每个受威胁侧翼各一个塔位（去重后）。"""
    ux, uy = _enemy_direction(centre, enemies, width, height)
    directions = [(ux, uy)]
    for tx, ty in _threat_directions(centre, own, enemies):
        if all(ux * tx + uy * ty < 0.9 for ux, uy in directions):
            directions.append((tx, ty))
    return [_front_anchor_for(centre, own, dx, dy) for dx, dy in directions]


def _front_ground_guard_count(own, anchor, cells: float) -> int:
    """前端锚点附近的地面塔数量（防空塔不算，它打不到地面）。"""
    limit = cells * cells
    ax, ay = float(anchor[0]), float(anchor[1])
    count = 0
    for unit, turret in _structures(own, "turret"):
        low = str(getattr(unit, "type", "")).lower()
        if "antiair" in low or "laserdefence" in low:
            continue
        if (turret.x - ax) ** 2 + (turret.y - ay) ** 2 <= limit:
            count += 1
    return count


def _ground_turret_count(own) -> int:
    """全部地面塔（防空/激光防御不算），含在建。"""
    count = 0
    for unit in own:
        if not getattr(unit, "building", False):
            continue
        low = str(getattr(unit, "type", "") or "").lower()
        if "turret" not in low and "defence" not in low:
            continue
        if "antiair" in low or "flak" in low or "laserdefence" in low:
            continue
        count += 1
    return count


def _ground_turret_cap(own) -> int:
    """总地面塔上限：2 + 每矿 1 座，封顶 8（用户反馈：塔太多）。"""
    return min(_TURRET_CAP_MAX, _TURRET_CAP_BASE + _extractor_count(own))


def _front_ground_turret_missing(own, enemies, world, pending_kinds=()) -> bool:
    """前端建筑是否还没有地面塔护着。

    The AI's *ground* raiders (hover tanks, scouts, c_tank) are what kill the
    extractors and collapse income; AA towers cannot shoot them.  This floor
    forces one *ground* turret in front of the most enemy-facing building.
    """
    centre = _own_command_center(own)
    if centre is None or world is None:
        return False
    if _ground_turret_count(own) >= _ground_turret_cap(own):
        return False
    anchors = _front_turret_anchors(
        centre, own, enemies, int(world[0]), int(world[1]))
    if all(_front_ground_guard_count(own, anchor, 9.0)
           for anchor in anchors):
        return False
    return not _pending_ground_turret(pending_kinds)


def _defence_ring_missing(own, enemies, world, pending_kinds=(),
                          escalate=False) -> bool:
    """前端塔环：基准 1 座，吃紧/中后期 2 座，且受总塔数上限约束。

    用户反馈（2026-12-01）：塔造得太多了。总地面塔按矿数收敛，到顶后
    只保留升级和补毁，不再往塔里堆钱。
    """
    centre = _own_command_center(own)
    if centre is None or world is None:
        return False
    if _pending_ground_turret(pending_kinds):
        return False
    if _ground_turret_count(own) >= _ground_turret_cap(own):
        return False
    anchors = _front_turret_anchors(
        centre, own, enemies, int(world[0]), int(world[1]))
    target = _TURRET_GUARDS_PER_POOL + (1 if escalate else 0)
    return any(_front_ground_guard_count(own, anchor, 9.0) < target
               for anchor in anchors)


def _unfinished_sites(own) -> list[Any]:
    """Own buildings still under construction, most advanced first."""
    sites = [
        unit for unit in own
        if getattr(unit, "building", False)
        and float(getattr(unit, "progress", 1.0)) < 1.0
    ]
    sites.sort(key=lambda unit: (-float(unit.progress), int(unit.unit_id)))
    return sites


def _resume_commands(site, builders) -> list[dict[str, Any]]:
    """Send the builders back to an already placed construction site.

    Re-issuing the same build order at the site's own cells makes the game's
    command system continue that construction instead of placing a new one.
    Returns an empty list when no builder exposes the matching action.
    """
    action = None
    footprint = None
    for builder in builders:
        for detail in _details(builder):
            if not _available(detail):
                continue
            if detail.get("building") is False:
                continue
            if _target_type(detail) != getattr(site, "type", None):
                continue
            if _action_id(detail) is None or _footprint(detail) is None:
                continue
            action, footprint = _action_id(detail), _footprint(detail)
            break
        if action is not None:
            break
    if action is None or footprint is None:
        return []
    point = getattr(site, "point", None)
    if point is None:
        return []
    builder_ids = sorted({
        int(builder.unit_id)
        for builder in builders
        if any(_action_id(detail) == action for detail in _details(builder))
    })
    if not builder_ids:
        return []
    return [{
        "kind": "build",
        "builder_ids": builder_ids,
        "building": site.type,
        "x": int(point.x) + int(footprint["ox"]),
        "y": int(point.y) + int(footprint["oy"]),
        "action": action,
        "footprint": dict(footprint),
    }]


def _builder_pending(own) -> bool:
    """True when a builder is already in some own building's production queue.

    The queue entry is funded gradually, so while one exists the planner must
    neither submit the order again (re-clicking restarts the queue entry: it sat
    at 0.8% and was re-clicked hundreds of times in show5-r20) nor let the
    combat factories spend the credits it still needs.
    """
    for unit in own:
        if not getattr(unit, "building", False):
            continue
        for item in getattr(unit, "production_queue", ()) or ():
            if not isinstance(item, Mapping):
                continue
            if _classify_unit(_target_type(item) or item.get("unit_type")) == "builder":
                return True
    return False


def _builder_offer_price(own):
    """Cheapest price to queue a builder from a completed, idle own building.

    ``None`` when no such place exists (nothing produces builders, or every
    producer is busy with another hull).  The command centre charges 500 and
    the mech factory is the other producer.  A producer that already has a
    builder in its queue is not counted here: the order is placed, and
    ``_builder_pending`` covers funding it.
    """
    best = None
    for unit in own:
        if not getattr(unit, "building", False):
            continue
        if float(getattr(unit, "progress", 1.0)) < 1.0:
            continue
        if len(getattr(unit, "production_queue", ()) or ()) != 0:
            continue
        for detail in _details(unit):
            if not _available(detail) or not detail.get("produces_unit"):
                continue
            if _classify_unit(_target_type(detail)) != "builder":
                continue
            cost = detail.get("cost")
            if type(cost) is int and cost > 0:
                if best is None or cost < best:
                    best = cost
            elif best is None:
                best = _BUILDER_FALLBACK_PRICE
    return best


def _builder_production(own) -> list[dict[str, Any]]:
    """Queue one builder from any completed production building.

    Without this, losing the single starting builder ends all construction
    for the rest of the match while funds pile up unspent.  It also mirrors the
    simulator's two starting builders, so the real game is not throughput
    starved by a single builder.
    """
    for unit in sorted(own, key=lambda item: int(item.unit_id)):
        if not getattr(unit, "building", False):
            continue
        if float(getattr(unit, "progress", 1.0)) < 1.0:
            continue
        queue = getattr(unit, "production_queue", ()) or ()
        if len(queue) != 0:
            continue
        for detail in _details(unit):
            if not _available(detail) or not detail.get("produces_unit"):
                continue
            if _classify_unit(_target_type(detail)) != "builder":
                continue
            action = _action_id(detail)
            unit_type = _target_type(detail)
            if action is None or unit_type is None:
                continue
            return [{
                "kind": "train",
                "factory": int(unit.unit_id),
                "unit_type": unit_type,
                "action": action,
            }]
    return []


def _build_command(base, own, enemies, map_data, *, air_threat=False,
                   allowed_builders=None, blocked_cells=None,
                   early_quiet=False, credits=None, force_ground=False,
                   turret_cap=None):
    price = _BUILD_PRICES.get(base)
    if credits is not None and price is not None and credits < price:
        # The site would stand empty until the credits arrive, and the runner
        # would later mark the cells as refused (that is how the air factory
        # kept failing in every match: ordered with 600 credits in hand).
        return None
    candidates = _build_candidates(own, base)
    if allowed_builders is not None:
        allowed = {int(unit.unit_id) for unit in allowed_builders}
        candidates = [
            candidate for candidate in candidates
            if int(candidate[0].unit_id) in allowed
        ]
    if not candidates:
        return None
    if base == "turret":
        # Let the situation pick the variant (AA vs ground ladder, tier and
        # cost); ``force_ground`` still rules out the anti-air towers.
        candidates = _prefer_turret(
            candidates, air_threat, credits=credits,
            enemy_air=_enemy_air_count(enemies), force_ground=force_ground,
            own=own)

    _, chosen = candidates[0]
    action = _action_id(chosen)
    building = _target_type(chosen)
    footprint = _footprint(chosen) or _DEFAULT_FOOTPRINT.get(base)
    if action is None or building is None or footprint is None:
        return None
    # 用户反馈（2026-12-01）：塔够用就停手，别把每轮的钱都堆成塔。
    # 所有建塔/防空/激光塔/修复湾的命令最终都走这里，硬上限放在唯一出口，
    # 任何策略投票、前端塔环或防空补位都越不过去。
    name_low = str(building).lower()
    if "laserdefence" in name_low:
        if _structure_count(own, "laserdefence") >= _LASER_DEFENCE_CAP:
            return None
    elif "antiair" in name_low or "flak" in name_low:
        if _aa_structure_count(own) >= _AA_MIN_TOWERS + 2:
            return None
    elif "repairbay" in name_low:
        if _named_structure_count(own, "repairbay") >= _REPAIR_BAY_CAP:
            return None
    elif base == "turret":
        cap = turret_cap if turret_cap is not None else _ground_turret_cap(own)
        if _ground_turret_count(own) >= cap:
            return None
    # ``price`` above is the *requested* base's price; a turret request that
    # was swapped to an anti-air tower costs 600, not 500.  Match-35 t=468:
    # the AA branch ordered (83,80) with exactly 500 credits, the game
    # charged 600, and the order was dropped.  Judge affordability on the
    # building that will actually be placed.
    detail_cost = chosen.get("cost")
    real_price = (float(detail_cost) if type(detail_cost) is int
                  else _structure_price(building))
    if credits is not None and real_price is not None and credits < real_price:
        return None

    # Only builders that expose the *same* action can join one build command;
    # the game rejects a batch whose builders resolve to different actions.
    builder_ids = sorted({
        int(unit.unit_id)
        for unit, detail in candidates
        if _action_id(detail) == action
    })
    if not builder_ids:
        return None

    site = _site_for(base, footprint, own, enemies, map_data, blocked_cells,
                     early_quiet=early_quiet)
    if site is None:
        return None
    if int(footprint.get("w", 1)) == 1 and int(footprint.get("h", 1)) == 1:
        # A 1x1 site (extractor) holds one builder at a time.  Sending two made
        # both walk to the same cell, the second collide, and the waypoint
        # vanish without construction (agent error
        # ``build_waypoint_disappeared_without_construction``): every extractor
        # rebuild in show9-r24 (231 s, 307 s, 333 s, 546 s) was ordered with two
        # builders and none was ever placed, so income stayed at zero after the
        # last extractor died at 199 s.  Keep the builder nearest the pool.
        points = {int(unit.unit_id): getattr(unit, "point", None)
                  for unit, _detail in candidates}
        builder_ids = [min(builder_ids, key=lambda uid: (
            (points[uid].x - site[0]) ** 2 + (points[uid].y - site[1]) ** 2
            if points.get(uid) is not None else 1 << 30))]
    return {
        "kind": "build",
        "builder_ids": builder_ids,
        "building": building,
        "x": int(site[0]),
        "y": int(site[1]),
        "action": action,
        "footprint": dict(footprint),
    }


def _air_threat(enemies) -> bool:
    """True when an enemy air unit is currently visible."""
    return any(getattr(unit, "domain", "") == "air" for unit in enemies)


_AIR_TRANSPORT_TYPES = frozenset({"dropship", "experimental_dropship"})


def _enemy_air_count(enemies) -> int:
    """可见敌方空中单位数；运输机不算制空威胁（否则整条产线都去造战斗机）。"""
    return sum(1 for unit in enemies
               if getattr(unit, "domain", "") == "air"
               and str(getattr(unit, "type", "")).lower()
               not in _AIR_TRANSPORT_TYPES)


def _prefer_turret(candidates, air_threat, credits=None, enemy_air=0,
                   force_ground=False, own=None):
    """Pick one turret variant by the situation via :func:`roles.turret_choice`."""
    options = []
    by_type: dict[str, tuple[Any, Mapping[str, Any]]] = {}
    for candidate in candidates:
        detail = candidate[1]
        name = _target_type(detail) or ""
        low = name.lower()
        cost = detail.get("cost")
        if type(cost) is not int:
            cost = None
        classified = _classify_building(name)
        tier = classified[1] if classified is not None else 1
        options.append({
            "type": low,
            "cost": cost,
            "aa": "antiair" in low,
            "tier": tier,
        })
        by_type.setdefault(low, candidate)
    counts: dict[str, int] = {}
    for unit in own or ():
        if not getattr(unit, "building", False):
            continue
        key = str(getattr(unit, "type", "")).lower()
        counts[key] = counts.get(key, 0) + 1
    chosen_type = roles.turret_choice(
        options, credits=credits, air_threat=air_threat, enemy_air=enemy_air,
        force_ground=force_ground, counts=counts)
    if chosen_type is not None and chosen_type in by_type:
        return [by_type[chosen_type]]

    def is_anti_air(detail) -> bool:
        return "antiair" in (_target_type(detail) or "").lower()

    preferred = [
        candidate for candidate in candidates
        if is_anti_air(candidate[1]) == air_threat
    ]
    return preferred or candidates


def _build_candidates(own, base):
    """(builder, action_detail) pairs for a tier-1 building of ``base``."""
    candidates: list[tuple[Any, Mapping[str, Any]]] = []
    for unit in own:
        if getattr(unit, "building", False):
            continue
        if getattr(unit, "domain", "") != "build":
            continue
        for detail in _details(unit):
            if not _available(detail):
                continue
            if detail.get("building") is False:
                continue
            target = _target_type(detail) or ""
            if base == "repairbay":
                if "repairbay" not in target.lower():
                    continue
            elif base == "turret":
                # All turret variants (any tier, including AA) compete; the
                # laser defence is a separate base and must not slip in.
                classified = _classify_building(target)
                if classified is None or classified[0] != "turret":
                    continue
                if "laserdefence" in target.lower():
                    continue
            elif base == "aaturret":
                # Anti-air turrets classify as plain turrets, so ask by name.
                if "antiair" not in target.lower():
                    continue
            elif base == "laserdefence":
                if "laserdefence" not in target.lower():
                    continue
            elif base == "seafactory":
                # 海工厂和其它工厂一样分类为 "factory"，必须按名字单独识别。
                if "seafactory" not in target.lower():
                    continue
            else:
                classified = _classify_building(target)
                if classified is None:
                    continue
                kind, tier = classified
                if tier != 1:
                    continue
                if base == "airfactory":
                    # Land/sea/mech factories all classify as "factory"; only
                    # the air one is an air factory.
                    if kind != "factory" or "airfactory" not in target.lower():
                        continue
                elif base == "mechfactory":
                    # The built-in AI builds mech factories too; the extended
                    # policy head (econ 8) asks for one explicitly.
                    if kind != "factory" or "mechfactory" not in target.lower():
                        continue
                elif kind != base:
                    continue
            if _action_id(detail) is None:
                continue
            # 代理端确认不了 footprint 的建筑（repairbay 与 Java 白名单大小写
            # 不一致）在游戏侧必被拒绝并封锁格子，先别请求；修好附件后自动恢复。
            if _footprint(detail) is None:
                continue
            candidates.append((unit, detail))
    if base == "factory":
        # Prefer the land factory: the AI's air units come through the air
        # factory choice (econ 7), so the plain "factory" action must not
        # silently become an air factory first.
        candidates.sort(
            key=lambda item: 0 if "landfactory" in
            (_target_type(item[1]) or "").lower() else 1)
    return candidates


def _site_for(base, footprint, own, enemies, map_data, blocked_cells=None,
              early_quiet=False):
    world = _read_map(map_data)
    if world is None:
        return None
    width, height, rows, resources = world

    centre = _own_command_center(own)
    if centre is None:
        return None

    if base == "extractor":
        return _resource_site(centre, resources, width, height, own, enemies,
                              blocked_cells, early_quiet=early_quiet)
    if base == "seafactory":
        # 海工厂只能落在水面上，且要贴着自己这一侧的岸（建筑工站在岸上施工）。
        return _water_site(centre, footprint, rows, width, height,
                           own, enemies, blocked_cells)
    anchor = None
    if base == "turret":
        # 用户反馈（2026-12-01）：塔要立在靠敌方的一侧，护住更接近敌方的
        # 建筑，而不是蹲在后方矿位。敌向优先用可见敌军，其次镜像基地。
        ux, uy = _enemy_direction(centre, enemies, width, height)
        far = _uncovered_extractor(centre, own)
        pool = _forward_pool(centre, resources, width, height, own, enemies,
                             blocked_cells)
        # 远端矿位/前出矿点有部队掩护时才把塔前推（塔跟着部队和矿走），
        # 否则守前端建筑。
        if (pool is not None
                and len(_combat_units(own)) >= _FORWARD_MIN_ARMY
                and _combat_near_cell(pool[0], pool[1], own,
                                      _FAR_SITE_ESCORT_CELLS)):
            # The army must actually be *at* the pool, not merely large:
            # match-36 t~235 had 13 tanks near the base, the pool 20 cells
            # out was judged "escorted", the builders walked alone and died.
            anchor = (pool[0] + ux * 2.0, pool[1] + uy * 2.0)
        elif (far is not None
              and _turrets_within(centre.point, own, 10.0) >= 1
              and _combat_near(far, own, _FAR_SITE_ESCORT_CELLS)):
            # A pool 15+ cells out cannot be covered from the base; once the
            # base has one turret, the next one goes beside the far extractor
            # (a little toward the enemy) so the income point is defensible.
            anchor = (far.x + ux * 2.0, far.y + uy * 2.0)
        else:
            # 多方向前线：优先补塔最少的受威胁方向（侧翼受敌时也会分到塔）。
            anchors = _front_turret_anchors(
                centre, own, enemies, width, height)
            anchor = min(
                anchors,
                key=lambda item: _front_ground_guard_count(own, item, 9.0))
    elif base == "laserdefence":
        # 激光防御塔跟着前端塔环走：立在最靠敌方建筑的后侧一两格，
        # 拦截打向塔/矿的炮弹，又不至于顶在最前面先被拆。
        ux, uy = _enemy_direction(centre, enemies, width, height)
        front = _front_building(centre, own, ux, uy)
        if front is not None:
            anchor = (float(front.x) - ux * 1.5, float(front.y) - uy * 1.5)
        else:
            anchor = (centre.point.x + ux * 3.0, centre.point.y + uy * 3.0)
    return _nearby_site(centre, footprint, rows, width, height, own, enemies,
                        blocked_cells, anchor=anchor, resources=resources)


def _cell_land_reachable(centre, x, y, rows, width, height):
    """目标格与基地是否在同一块可走陆地（岛上矿只能走运输船）。"""
    if centre is None or not rows or width <= 0 or height <= 0:
        return True
    labels = _land_regions(rows, width, height)

    def label_at(px, py):
        px, py = int(px), int(py)
        if not (0 <= px < width and 0 <= py < height):
            return -1
        if labels[py][px] >= 0:
            return labels[py][px]
        snapped = terrain.nearest_walkable(rows, px, py, max_radius=6)
        if snapped is None:
            return -1
        return labels[snapped[1]][snapped[0]]

    base = label_at(centre.point.x, centre.point.y)
    target = label_at(x, y)
    if base < 0 or target < 0:
        return True
    return base == target


def _early_quiet_limit(centre, resources, width, height, rows, own, enemies,
                       occupied, blocked) -> float:
    """早期安静窗口的矿池半径（平方）。基地环内可用矿池不足两个时放宽。

    42 格是 Dire_Straight 调出来的：家门口两座矿都在 30 格内。换图后
    家门口只有一座矿、第二座在 43~55 格，开局经济永远起不来。
    """
    base_limit = _EARLY_EXTRACTOR_CELLS ** 2
    stretch = _EARLY_QUIET_STRETCH_CELLS ** 2
    turrets = [point for _unit, point in _structures(own, "turret")]
    near = 0
    for x, y in resources:
        if not (0 <= x < width and 0 <= y < height):
            continue
        if (x, y) in occupied or (x, y) in blocked:
            continue
        if not _cell_land_reachable(centre, x, y, rows, width, height):
            continue
        distance = (x - centre.point.x) ** 2 + (y - centre.point.y) ** 2
        if distance > stretch:
            continue
        if _under_enemy_guns(x, y, enemies, turrets):
            continue
        if distance <= base_limit:
            near += 1
    if near >= 2:
        return base_limit
    return stretch


def _resource_site(centre, resources, width, height, own, enemies,
                   blocked_cells=None, early_quiet=False):
    """Nearest free resource cell to the own command centre."""
    occupied = _occupied_cells(own, enemies)
    blocked = blocked_cells or ()
    rows = _MAP_STATE.get("rows")
    if not rows or len(rows) != height or len(rows[0]) != width:
        rows = None
    best = None
    scale = _expansion_scale(own)
    reach = (_MAX_EXTRACTOR_CELLS * scale) ** 2
    covered_reach = (_COVERED_EXTRACTOR_CELLS * scale) ** 2
    cover = _COVER_CELLS ** 2
    turrets = [point for _unit, point in _structures(own, "turret")]
    escort_ready = len(_combat_units(own)) >= _FAR_POOL_ESCORT_ARMY
    early_limit = _early_quiet_limit(centre, resources, width, height, rows,
                                     own, enemies, occupied, blocked)
    now = float(_MAP_STATE.get("game_s", 0.0) or 0.0)
    for x, y in resources:
        if not (0 <= x < width and 0 <= y < height):
            continue
        if (x, y) in occupied or (x, y) in blocked:
            continue
        # 扩图放大的是陆地搜索半径；隔水/岛上的矿由 ferry 逻辑走运输船，
        # 不能给步行建造者下 build（实测 101,6 岛矿反复派 builder 去送死）。
        if not _cell_land_reachable(centre, x, y, rows, width, height):
            continue
        distance = (x - centre.point.x) ** 2 + (y - centre.point.y) ** 2
        limit = reach
        if any((x - turret.x) ** 2 + (y - turret.y) ** 2 <= cover
               for turret in turrets):
            limit = covered_reach
        elif early_quiet and not escort_ready:
            limit = early_limit
        if distance > limit:
            continue
        # A pool farther than the home ring is an unescorted builder walk.
        # Match-34 lost builders 255/260 at t=235/243 walking to (65,54) and
        # (52,49) after the enemy air factory at (67,49) took the mid pools;
        # the far-turret escort rule (pitfall 27) never covered the extractor
        # walks themselves.  The early expansion stays exempt (no army exists
        # yet and the half-map is quiet), and so does a turret-covered site;
        # otherwise an own combat unit has to be near the pool — unless the
        # army is big enough to send an escort (show49 stayed on one extractor
        # for a full match because the mid pools never met the 14-cell rule).
        if (not early_quiet
                and distance > _EXTRACTOR_ESCORT_CELLS ** 2):
            covered = _combat_near_cell(x, y, own, _FAR_SITE_ESCORT_CELLS)
            if _enemy_recent_near(x, y, now):
                # 45 秒内附近见过敌人：不管家里安不安静，必须有军队贴着矿。
                if not covered:
                    continue
            elif not (covered
                      or _far_walk_escorted(centre, own, enemies)
                      or _escort_can_be_sent(x, y, own, enemies)):
                continue
        if _under_enemy_guns(x, y, enemies, turrets):
            continue
        # 刚清掉的那一路：优先去铺那边的矿（吃对方留下的经济点）。
        key = (-_cleared_side_bonus(x, y, now), distance, y, x)
        if best is None or key < best[0]:
            best = (key, x, y)
    if best is None:
        return None
    return best[1], best[2]


def _extractor_cap(obs, map_data) -> int:
    """Upper bound on extractors: as many pools as the base can reach by land.

    ``MAX_EXTRACTORS`` was a flat 6, sized for Dire_Straight's 6 pools.  On a
    20-pool map (Hills) the built-in AI fills 19 pools while the bot stalls at
    5-6, a 3-7x income gap that snowballs into a loss.  Count the land-reachable
    pools (island pools need a ferry, not a walking builder) and never drop
    below ``MAX_EXTRACTORS`` so a sparse map keeps its old floor.
    """
    world = _read_map(map_data)
    centre = _own_command_center(tuple(getattr(obs, "own", None) or ()))
    if world is None or centre is None:
        return MAX_EXTRACTORS
    width, height, rows, resources = world
    reachable = 0
    for x, y in resources:
        if 0 <= x < width and 0 <= y < height and _cell_land_reachable(
                centre, x, y, rows, width, height):
            reachable += 1
    return max(MAX_EXTRACTORS, reachable)


def free_extractor_sites(obs, map_data, blocked_cells=None,
                         pending_cells=None) -> int | None:
    """How many pools an extractor could actually be placed on right now.

    The macro used to ask for "build another extractor" whenever its count was
    below target, which after the AI took the contested pools meant asking for
    the rest of the match (1v1zo: 1466 of 2258 decisions) and never reaching
    the upgrade rules.  This mirrors the per-pool rules of ``_resource_site``
    (reach, turret cover, early expansion, enemy guns, occupancy) without
    choosing a single nearest site.

    ``None`` means "cannot tell" (no map or no command centre yet); the macro
    keeps its old assumption in that case.
    """
    own = tuple(getattr(obs, "own", None) or ())
    enemies = tuple(getattr(obs, "enemies", None) or ())
    world = _read_map(map_data)
    centre = _own_command_center(own)
    if world is None or centre is None:
        return None
    width, height, _rows, resources = world
    reserved = set(blocked_cells or ())
    reserved.update(pending_cells or ())
    occupied = _occupied_cells(own, enemies)
    turrets = [point for _unit, point in _structures(own, "turret")]
    game_s = float(getattr(obs, "game_s", 0.0) or 0.0)
    early_quiet = game_s < _EARLY_EXPANSION_UNTIL_S and not enemies
    escort_ready = len(_combat_units(own)) >= _FAR_POOL_ESCORT_ARMY
    scale = _expansion_scale(own, game_s)
    near = (_MAX_EXTRACTOR_CELLS * scale) ** 2
    covered = (_COVERED_EXTRACTOR_CELLS * scale) ** 2
    cover = _COVER_CELLS ** 2
    early_limit = _early_quiet_limit(centre, resources, width, height, _rows,
                                     own, enemies, occupied, reserved)
    count = 0
    for x, y in resources:
        if not (0 <= x < width and 0 <= y < height):
            continue
        if (x, y) in occupied or (x, y) in reserved:
            continue
        if not _cell_land_reachable(centre, x, y, _rows, width, height):
            continue
        distance = (x - centre.point.x) ** 2 + (y - centre.point.y) ** 2
        limit = near
        if any((x - turret.x) ** 2 + (y - turret.y) ** 2 <= cover
               for turret in turrets):
            limit = covered
        elif early_quiet and not escort_ready:
            limit = early_limit
        if distance > limit:
            continue
        # Same escort rule as ``_resource_site``: the count drives the
        # ``saving_for_extractor`` freeze, so it must not promise a pool the
        # site picker would refuse.  Army size alone is not an escort
        # (``_far_walk_escorted``): show51 kept sending builders to 45-cell
        # pools while the army fought raiders at home, and lost every builder.
        if (not early_quiet
                and distance > _EXTRACTOR_ESCORT_CELLS ** 2):
            covered = _combat_near_cell(x, y, own, _FAR_SITE_ESCORT_CELLS)
            if _enemy_recent_near(x, y, game_s):
                if not covered:
                    continue
            elif not (covered
                      or _far_walk_escorted(centre, own, enemies)
                      or _escort_can_be_sent(x, y, own, enemies)):
                continue
        if _under_enemy_guns(x, y, enemies, turrets):
            continue
        count += 1
    return count


def _far_pool_escort_target(own, enemies, map_data, blocked_cells=None):
    """Army escort point for an unclaimed pool beyond the home ring.

    show49 (t=3000): the bot held one extractor the whole match while the
    pools 39~43 cells out sat free; the army idled at the command centre
    because no movement rule ever sent it there.  Returns the pool the site
    picker would take next when it is far enough to need the army, else None.
    """
    world = _read_map(map_data)
    centre = _own_command_center(own)
    if world is None or centre is None:
        return None
    if len(_combat_units(own)) < _FAR_POOL_ESCORT_ARMY:
        return None
    width, height, _rows, resources = world
    site = _resource_site(centre, resources, width, height, own, enemies,
                          blocked_cells=blocked_cells)
    if site is None:
        return None
    distance = ((site[0] - centre.point.x) ** 2
                + (site[1] - centre.point.y) ** 2)
    if distance <= _EXTRACTOR_ESCORT_CELLS ** 2:
        return None
    return site


def _forward_pool(centre, resources, width, height, own, enemies,
                  blocked_cells=None):
    """Nearest unclaimed pool just outside the safe radius (turret-creep target)."""
    occupied = _occupied_cells(own, enemies)
    blocked = blocked_cells or ()
    rows = _MAP_STATE.get("rows")
    if not rows or len(rows) != height or (width and len(rows[0]) != width):
        rows = None
    turrets = [point for _unit, point in _structures(own, "turret")]
    cover = _COVER_CELLS ** 2
    scale = _expansion_scale(own)
    near = (_MAX_EXTRACTOR_CELLS * scale) ** 2
    far = (_COVERED_EXTRACTOR_CELLS * scale) ** 2
    best = None
    for x, y in resources:
        if not (0 <= x < width and 0 <= y < height):
            continue
        if (x, y) in occupied or (x, y) in blocked:
            continue
        if _under_enemy_guns(x, y, enemies):
            continue
        if not _cell_land_reachable(centre, x, y, rows, width, height):
            continue
        distance = (x - centre.point.x) ** 2 + (y - centre.point.y) ** 2
        if not near < distance <= far:
            continue
        if any((x - turret.x) ** 2 + (y - turret.y) ** 2 <= cover
               for turret in turrets):
            continue  # already covered: the extractor can be built directly
        key = (distance, y, x)
        if best is None or key < best[0]:
            best = (key, x, y)
    return (best[1], best[2]) if best else None


def _enemy_near(centre, enemies, cells: float) -> bool:
    """True when a visible enemy combat unit is within ``cells`` of a point."""
    if centre is None:
        return False
    point = getattr(centre, "point", None)
    if point is None:
        return False
    limit = cells * cells
    for unit in enemies or ():
        if getattr(unit, "domain", "") == "build":
            continue  # an enemy builder is not a threat to an expansion
        position = getattr(unit, "point", None)
        if position is None:
            continue
        if (position.x - point.x) ** 2 + (position.y - point.y) ** 2 <= limit:
            return True
    return False


def _combat_near(point, own, cells: float) -> bool:
    """True when an own combat unit stands within ``cells`` of ``point``.

    A far-pool turret or extractor is only worth ordering while the army is
    there to keep the builder alive; a lone builder walking into fog is dead
    money (match-32 lost both builders this way).
    """
    if point is None:
        return False
    limit = cells * cells
    for unit in _combat_units(own):
        position = getattr(unit, "point", None)
        if position is None:
            continue
        if (position.x - point.x) ** 2 + (position.y - point.y) ** 2 <= limit:
            return True
    return False


def _combat_near_cell(x, y, own, cells: float) -> bool:
    """``_combat_near`` for a bare grid cell (see the extractor escort rule)."""
    limit = cells * cells
    for unit in _combat_units(own):
        position = getattr(unit, "point", None)
        if position is None:
            continue
        if (position.x - x) ** 2 + (position.y - y) ** 2 <= limit:
            return True
    return False


def _far_walk_escorted(centre, own, enemies) -> bool:
    """远矿步行是否真有护卫可派。

    show51（t=162 起）军队规模够 4 个，但敌人一直在家里骚扰，远矿步行的
    建造者一个接一个死在路上（base 到 (23,53)/(79,52) 都是 45+ 格），
    经济从 3 矿掉到 1 矿再没起来。只有“军队成规模且家门口没有敌军”才算
    有空护送；否则远矿等门口安静、护卫真能过去再建。

    show52（t~600）：敌军在家门口持续骚扰，这条规则让 39 格的中矿整局
    没人去，收入死在 1 座矿。家里敌兵明显少于我方军队（两倍以上）时，
    军队有余力分兵护送，远矿按 ``_far_pool_escort_target`` 照建。
    """
    army = len(_combat_units(own))
    if army < _FAR_POOL_ESCORT_ARMY:
        return False
    if centre is None or getattr(centre, "point", None) is None:
        return False
    limit = _HOME_THREAT_CELLS ** 2
    intruders = 0
    for unit in enemies or ():
        if getattr(unit, "building", False):
            continue
        point = getattr(unit, "point", None)
        if point is None:
            continue
        if ((point.x - centre.point.x) ** 2
                + (point.y - centre.point.y) ** 2 <= limit):
            intruders += 1
    return intruders * 2 < army


def _escort_can_be_sent(x, y, own, enemies) -> bool:
    """军队够 2 人且矿池 10 格内没有可见敌军：可以先派护送去建。

    show52/53 的远矿死锁：门口有零星骚扰时 ``_far_walk_escorted`` 为假，
    矿池永远选不上 → 收入整局卡在 1 座矿。10 格内确实没有敌军时，
    2 人护送队（``_FAR_POOL_ESCORT``）足以应付路上单个骚扰者。
    """
    if len(_combat_units(own)) < _FAR_POOL_ESCORT_ARMY:
        return False
    limit = _ESCORT_POOL_CLEAR_CELLS ** 2
    for unit in enemies or ():
        if getattr(unit, "building", False):
            continue
        point = getattr(unit, "point", None)
        if point is None:
            continue
        if (point.x - x) ** 2 + (point.y - y) ** 2 <= limit:
            return False
    return True


def _under_enemy_guns(x, y, enemies, turrets=None) -> bool:
    """True when a visible enemy is close enough to a site to punish it.

    A site under our own turret cover is still worth building.  In show6-r21
    the AI parked two artillery 14 cells from the home pool (10 cells from the
    command centre, inside two own turrets) and this rule then refused every
    extractor rebuild: two idle builders held 423 credits from 232 s to the end
    and the match was lost with zero income.  The turret trades with the guns;
    losing a 700-credit extractor beats losing all income.
    """
    if turrets:
        cover = _COVER_CELLS ** 2
        if any((x - turret.x) ** 2 + (y - turret.y) ** 2 <= cover
               for turret in turrets):
            return False
    clearance = _ENEMY_BUILD_CLEARANCE ** 2
    for unit in enemies or ():
        point = getattr(unit, "point", None)
        if point is None:
            continue
        if (x - point.x) ** 2 + (y - point.y) ** 2 < clearance:
            return True
    return False


def _nearby_site(centre, footprint, rows, width, height, own, enemies,
                 blocked_cells=None, anchor=None, resources=()):
    """Nearest footprint-sized free, buildable rectangle around the centre.

    ``blocked_cells`` are cells the game refused to build on earlier (the
    client cannot see the reason, so the placement is simply avoided).
    """
    if footprint is None:
        return None
    w, h = footprint["w"], footprint["h"]
    occupied = _occupied_cells(own, enemies)
    blocked = blocked_cells or ()
    # 资源格周围一圈是矿点道具，点击锚点落在这里会被游戏静默拒绝
    # （match-37 在 (83,78) 反复 refused，而 (81,75)/(81,77) 落成过）。
    pool_cells = {(int(px), int(py)) for px, py in (resources or ())}
    pool_clear = {(px + dx, py + dy) for px, py in pool_cells
                  for dx in (-1, 0, 1) for dy in (-1, 0, 1)}
    # A unit standing inside the footprint blocks the placement in the real
    # game even though the order is accepted: match-31's mechFactory at
    # (88,88) timed out as "refused" with the assigned builder at (89,89)
    # inside it, while the same 3x5 footprint accepted a land factory at t=430
    # with no unit there.  The base cluster is usually crowded with the idle
    # army, so treat unit cells as occupied.
    unit_cells = {
        (int(unit.point.x), int(unit.point.y))
        for unit in (*own, *enemies)
        if not getattr(unit, "building", False)
        and getattr(unit, "point", None) is not None
    }

    cx, cy = int(centre.point.x), int(centre.point.y)
    ax, ay = anchor if anchor is not None else (cx, cy)
    # The search window must contain the anchor: a forward turret (e.g. beside
    # a far extractor) can sit more than ``_SEARCH_RADIUS`` from the centre.
    x_min = max(0, int(min(cx, ax)) - _SEARCH_RADIUS)
    x_max = min(width - w, int(max(cx, ax)) + _SEARCH_RADIUS)
    y_min = max(0, int(min(cy, ay)) - _SEARCH_RADIUS)
    y_max = min(height - h, int(max(cy, ay)) + _SEARCH_RADIUS)
    if x_max < x_min or y_max < y_min:
        return None

    best = None
    spill = None
    for x in range(x_min, x_max + 1):
        for y in range(y_min, y_max + 1):
            if not _rect_free(x, y, w, h, occupied):
                continue
            if not _rect_free(x, y, w, h, unit_cells):
                continue
            if not _rect_buildable(rows, x, y, w, h):
                continue
            if _rect_blocked(x, y, w, h, blocked):
                continue
            # 锚点（点击格）避开矿道具区；footprint 压到一格仍能落成。
            if (x, y) in pool_clear:
                continue
            # 大建筑：施工位必须贴边站得下，且周围单位越少越好。实验工厂
            # 5x7 在基地里连续被拒（match-12/13，每次封 35 格），就是因为
            # 工地周围全是走动的部队，建造者到了也启动不了。
            ring_units = 0
            if w * h >= _LARGE_FOOTPRINT_CELLS:
                if not _rect_stand_cell(rows, x, y, w, h, occupied):
                    continue
                ring_units = _ring_unit_count(unit_cells, x, y, w, h)
            rect_cx = x + (w - 1) / 2.0
            rect_cy = y + (h - 1) / 2.0
            ax, ay = anchor if anchor is not None else (cx, cy)
            distance = (rect_cx - ax) ** 2 + (rect_cy - ay) ** 2
            key = (distance, ring_units, y, x)
            # 用户反馈：部队常被自己的建筑堵住。优先选不会和对侧建筑
            # 夹成墙的位置，实在没有才退回最近点。
            if _wall_sides(occupied, x, y, w, h):
                if spill is None or key < spill[0]:
                    spill = (key, x, y)
            elif best is None or key < best[0]:
                best = (key, x, y)
    chosen = best if best is not None else spill
    if chosen is None:
        return None
    return chosen[1], chosen[2]


_SEA_SHORE_REACH = 4
# 海工厂选址按整张图扫一遍（旧实现只看基地 ±24 格，Dire_Straight 上
# 基地 40 格内没有水，海工厂整局没建过）。候选按地图缓存。
_WATER_SITE_CACHE = {"key": None, "candidates": ()}


def _rect_water(rows, x, y, w, h, pad=0) -> bool:
    """footprint 都是水面格（只认 "~"）；``pad`` 额外要求外圈也是水。"""
    for dy in range(-pad, h + pad):
        ny = y + dy
        if ny < 0 or ny >= len(rows):
            return False
        row = rows[ny]
        for dx in range(-pad, w + pad):
            nx = x + dx
            if nx < 0 or nx >= len(row) or row[nx] != "~":
                return False
    return True


def _shore_cell(rows, x, y, w, h, reach=_SEA_SHORE_REACH):
    """footprint 外圈 ``reach`` 格内最近的可站人岸格（建筑工施工位）。"""
    best = None
    for dy in range(-reach, h + reach):
        for dx in range(-reach, w + reach):
            if 0 <= dx < w and 0 <= dy < h:
                continue
            cx, cy = x + dx, y + dy
            if not terrain.walkable_at(rows, cx, cy):
                continue
            ox = max(0, x - cx, cx - (x + w - 1))
            oy = max(0, y - cy, cy - (y + h - 1))
            key = (max(ox, oy), ox + oy, cy, cx)
            if best is None or key < best[0]:
                best = (key, cx, cy)
    return None if best is None else (best[1], best[2])


def _shore_water_candidates(rows, width, height, w, h):
    """全图所有贴岸的全水 footprint（按地图缓存，含最近的岸格）。"""
    key = (rows, width, height, w, h)
    if _WATER_SITE_CACHE.get("key") == key:
        return _WATER_SITE_CACHE.get("candidates") or ()
    found = []
    for y in range(0, height - h + 1):
        for x in range(0, width - w + 1):
            if rows[y][x] != "~":
                continue
            if not _rect_water(rows, x, y, w, h):
                continue
            shore = _shore_cell(rows, x, y, w, h)
            if shore is None:
                continue
            found.append((x, y, shore))
    _WATER_SITE_CACHE["key"] = key
    _WATER_SITE_CACHE["candidates"] = tuple(found)
    return _WATER_SITE_CACHE["candidates"]


def _water_site(centre, footprint, rows, width, height, own, enemies,
                blocked_cells=None):
    """海工厂选址：全图贴岸、全水面的 footprint，离基地最近且岸上可达。"""
    if footprint is None:
        return None
    w, h = footprint["w"], footprint["h"]
    if w > width or h > height:
        return None
    occupied = _occupied_cells(own, enemies)
    blocked = blocked_cells or ()
    unit_cells = {
        (int(unit.point.x), int(unit.point.y))
        for unit in (*own, *enemies)
        if not getattr(unit, "building", False)
        and getattr(unit, "point", None) is not None
    }
    cx, cy = int(centre.point.x), int(centre.point.y)
    candidates = _shore_water_candidates(rows, width, height, w, h)
    if not candidates:
        return None
    ranked = sorted(candidates, key=lambda item: (
        (item[0] + (w - 1) / 2.0 - cx) ** 2
        + (item[1] + (h - 1) / 2.0 - cy) ** 2, item[1], item[0]))
    checked = 0
    for x, y, shore in ranked:
        if not _rect_free(x, y, w, h, occupied):
            continue
        if not _rect_free(x, y, w, h, unit_cells):
            continue
        if _rect_blocked(x, y, w, h, blocked):
            continue
        checked += 1
        # 建筑工得从基地走到岸边；隔水/孤岛的岸不要（船只之后能到，
        # 但施工位在陆上）。最近的几个候选先试，BFS 有缓存。
        if terrain.ground_reachable(rows, (cx, cy), shore):
            return x, y
        if checked >= 24:
            break
    return None


def _wall_sides(occupied, x, y, w, h) -> bool:
    """footprint 南北（或东西）两侧都贴着建筑时等于砌了一堵墙。"""
    north = any((x + dx, y - 1) in occupied for dx in range(w))
    south = any((x + dx, y + h) in occupied for dx in range(w))
    west = any((x - 1, y + dy) in occupied for dy in range(h))
    east = any((x + w, y + dy) in occupied for dy in range(h))
    return (north and south) or (west and east)


def _rect_blocked(x, y, w, h, blocked) -> bool:
    if not blocked:
        return False
    return any((x + dx, y + dy) in blocked for dy in range(h) for dx in range(w))


def _rect_free(x, y, w, h, occupied) -> bool:
    for dy in range(h):
        for dx in range(w):
            if (x + dx, y + dy) in occupied:
                return False
    return True


def _rect_buildable(rows, x, y, w, h) -> bool:
    for dy in range(h):
        row = rows[y + dy]
        for dx in range(w):
            if row[x + dx] in _UNBUILDABLE:
                return False
    return True


def _rect_stand_cell(rows, x, y, w, h, occupied) -> bool:
    """footprint 外圈一格内是否有可站人的施工位（建筑工得贴着工地）。"""
    for dy in range(-1, h + 1):
        for dx in range(-1, w + 1):
            if 0 <= dx < w and 0 <= dy < h:
                continue
            cx, cy = x + dx, y + dy
            if cy < 0 or cy >= len(rows):
                continue
            if cx < 0 or cx >= len(rows[cy]):
                continue
            if rows[cy][cx] in _UNBUILDABLE:
                continue
            if (cx, cy) in occupied:
                continue
            return True
    return False


def _ring_unit_count(unit_cells, x, y, w, h) -> int:
    """footprint 外圈一格里的单位数（大建筑选址时越少越稳）。"""
    count = 0
    for dy in range(-1, h + 1):
        for dx in range(-1, w + 1):
            if 0 <= dx < w and 0 <= dy < h:
                continue
            if (x + dx, y + dy) in unit_cells:
                count += 1
    return count


def _occupied_cells(own, enemies) -> set[tuple[int, int]]:
    """Cells covered by known own/visible-enemy buildings."""
    cells: set[tuple[int, int]] = set()
    for unit in (*own, *enemies):
        if not getattr(unit, "building", False):
            continue
        point = getattr(unit, "point", None)
        if point is None:
            continue
        px, py = int(point.x), int(point.y)
        footprint = getattr(unit, "footprint", None)
        # The agent reports footprint as a dict ``{"w", "h", "ox", "oy"}`` in
        # the observation (a 4-tuple appears only in hand-built fixtures).
        # Reading only the tuple form left every real building reserving its
        # anchor cell alone, so a 3x5 factory was placed overlapping the 3x4
        # command centre and the game refused it (show14-r29: the second
        # factory at (91,83) was refused, leaving one factory all match).
        if isinstance(footprint, Mapping):
            try:
                w = int(footprint.get("w", 1))
                h = int(footprint.get("h", 1))
                ox = int(footprint.get("ox", 0))
                oy = int(footprint.get("oy", 0))
            except (TypeError, ValueError):
                w = h = 1
                ox = oy = 0
            left, top = px + ox, py + oy
        elif (isinstance(footprint, tuple) and len(footprint) == 4
                and all(type(value) is int for value in footprint)):
            w, h, ox, oy = footprint
            left, top = px + ox, py + oy
        else:
            # Unknown footprint: conservatively reserve the anchor cell only.
            w = h = 1
            left, top = px, py
        if w < 1 or h < 1:
            w = h = 1
        for dy in range(h):
            for dx in range(w):
                cells.add((left + dx, top + dy))
    return cells


# ------------------------------------------------------------------ upgrade
def _upgrade_risk(unit, base, own, enemies, map_data) -> bool:
    """True when upgrading ``unit`` is a losing bet: the enemy is too close.

    升级是永久投资，被拆掉连同升级钱一起亏；所以只给安全的矿升级。
    """
    point = getattr(unit, "point", None)
    if point is None:
        return True
    x, y = float(point.x), float(point.y)
    if _under_enemy_guns(int(x), int(y), enemies):
        return True
    # 有自家塔覆盖的矿升级是划算的：塔会先打掉骚扰者，22 格的风筝兵不该
    # 把 T3（4000 换 +8/s）永久锁死（show56-r73 整局只有 T2）。覆盖时只在
    # 敌军几乎贴脸（8 格）才放弃升级。
    covered = any((x - turret.x) ** 2 + (y - turret.y) ** 2 <= _COVER_CELLS ** 2
                  for _unit, turret in _structures(own, "turret"))
    danger = (8.0 if covered else _UPGRADE_DANGER_CELLS) ** 2
    for other in enemies or ():
        if getattr(other, "domain", "") == "build":
            continue
        position = getattr(other, "point", None)
        if position is None:
            continue
        if (position.x - x) ** 2 + (position.y - y) ** 2 <= danger:
            return True
    guess = _enemy_base_guess(own, map_data)
    if guess is not None:
        gx, gy = guess
        if (gx - x) ** 2 + (gy - y) ** 2 <= _UPGRADE_ENEMY_BASE_CELLS ** 2:
            return True
    return False


def _upgrade_queued(unit, action) -> bool:
    """True when this upgrade action is already in the building's queue.

    The agent's receipt reports ``queue_count_after=1``; re-clicking the same
    upgrade while it builds wastes a second 2000 credits and restarts the
    queue entry, which is how factories stayed unupgraded for 40 minutes.
    """
    queue = getattr(unit, "production_queue", None) or ()
    for item in queue:
        if isinstance(item, Mapping) and str(item.get("action") or "") == str(action):
            return True
    return False


def _upgrade_cost(base, own, skip=None):
    """Cheapest upgrade price available on finished ``base`` buildings.

    ``None`` when nothing can be upgraded (no building of that class yet, or
    everything already at the top tier).  Used to decide whether the planner
    should bank credits for the upgrade instead of buying units.  ``skip``
    lets callers exclude unsafe targets (upgrade risk).
    """
    best = None
    for unit in own:
        if not getattr(unit, "building", False):
            continue
        if float(getattr(unit, "progress", 1.0)) < 1.0:
            continue
        current = _classify_building(getattr(unit, "type", ""))
        if current is None:
            continue
        # 海工厂按 seafactory 分类，但它和陆军/空军/机械工厂同属“工厂升级”
        # 这一档（用户 2026-12-02：海军基地也要学会升级）。
        same_class = (current[0] == base
                      or (base == "factory" and current[0] == "seafactory"))
        if not same_class:
            continue
        if skip is not None and skip(unit):
            continue
        choice = _upgrade_detail(unit, base, current[1],
                                 own=own, credits=None)
        if choice is None:
            continue
        _target_type_name, _action, cost = choice
        if _upgrade_queued(unit, _action):
            continue
        if cost is not None and (best is None or cost < best):
            best = cost
    return best


def _mech_factory_upgrade(own, credits=None):
    """机械工厂 T2 升级命令（用户 2026-12-01：机械厂也要升级）。

    mechFactoryT2（4000）解锁 mechMinigun/Laser/Lightning 等高级机甲线。
    """
    best = None
    for unit in own:
        if not getattr(unit, "building", False):
            continue
        if float(getattr(unit, "progress", 1.0)) < 1.0:
            continue
        if "mechfactory" not in str(getattr(unit, "type", "") or "").lower():
            continue
        if _factory_class_advanced(unit, "mechfactory"):
            continue
        classified = _classify_building(getattr(unit, "type", ""))
        if classified is None:
            continue
        choice = _upgrade_detail(unit, "factory", classified[1], own=own,
                                 credits=credits)
        if choice is None:
            continue
        target_type, action, cost = choice
        if _upgrade_queued(unit, action):
            continue
        key = (cost if cost is not None else 1 << 30, int(unit.unit_id))
        if best is None or key < best[0]:
            best = (key, unit, target_type, action, cost)
    if best is None:
        return None
    _, unit, target_type, action, cost = best
    if credits is not None and cost is not None and credits < cost:
        return None
    return {
        "kind": "upgrade",
        "target_unit_id": int(unit.unit_id),
        "building": target_type or str(getattr(unit, "type", "") or ""),
        "action": action,
        "cost": cost,
        "x": int(unit.point.x),
        "y": int(unit.point.y),
    }


def _mech_upgrade_cost(own):
    command = _mech_factory_upgrade(own, credits=None)
    return None if command is None else command.get("cost")


def _sea_factory_upgrade(own, credits=None):
    """海军工厂 T2 升级（用户 2026-12-02：海军基地也要学会升级）。

    海工厂的升级是编译内置的空目标 upgrade（实测价 2000，upgrade=True），
    T1 菜单只有 7 种船；升到 T2 后才出现 heavyAAShip/heavyBattleship/
    heavyMissileShip/heavySub/nautilus 和实验航母。
    """
    best = None
    for unit in own:
        if not getattr(unit, "building", False):
            continue
        if float(getattr(unit, "progress", 1.0)) < 1.0:
            continue
        if "seafactory" not in str(getattr(unit, "type", "") or "").lower():
            continue
        classified = _classify_building(getattr(unit, "type", ""))
        if classified is None or classified[0] != "seafactory":
            continue
        if classified[1] >= 2:
            continue
        choice = _upgrade_detail(unit, "factory", classified[1], own=own,
                                 credits=credits)
        if choice is None:
            continue
        target_type, action, cost = choice
        if _upgrade_queued(unit, action):
            continue
        key = (cost if cost is not None else 1 << 30, int(unit.unit_id))
        if best is None or key < best[0]:
            best = (key, unit, target_type, action, cost)
    if best is None:
        return None
    _, unit, target_type, action, cost = best
    if credits is not None and cost is not None and credits < cost:
        return None
    return {
        "kind": "upgrade",
        "target_unit_id": int(unit.unit_id),
        "building": target_type or str(getattr(unit, "type", "") or ""),
        "action": action,
        "cost": cost,
        "x": int(unit.point.x),
        "y": int(unit.point.y),
    }


def _sea_factory_upgrade_cost(own):
    command = _sea_factory_upgrade(own, credits=None)
    return None if command is None else command.get("cost")


def _laser_defence_upgrade(own, credits=None):
    """激光防御塔的升级（id 102，2000）：射程/充能/血量。"""
    best = None
    for unit in own:
        if not getattr(unit, "building", False):
            continue
        if float(getattr(unit, "progress", 1.0)) < 1.0:
            continue
        if "laserdefence" not in str(getattr(unit, "type", "") or "").lower():
            continue
        classified = _classify_building(getattr(unit, "type", ""))
        if classified is None:
            continue
        choice = _upgrade_detail(unit, "turret", classified[1], own=own,
                                 credits=credits)
        if choice is None:
            continue
        target_type, action, cost = choice
        if _upgrade_queued(unit, action):
            continue
        key = (cost if cost is not None else 1 << 30, int(unit.unit_id))
        if best is None or key < best[0]:
            best = (key, unit, target_type, action, cost)
    if best is None:
        return None
    _, unit, target_type, action, cost = best
    if credits is not None and cost is not None and credits < cost:
        return None
    return {
        "kind": "upgrade",
        "target_unit_id": int(unit.unit_id),
        "building": target_type or str(getattr(unit, "type", "") or ""),
        "action": action,
        "cost": cost,
        "x": int(unit.point.x),
        "y": int(unit.point.y),
    }


def _laser_defence_upgrade_cost(own):
    command = _laser_defence_upgrade(own, credits=None)
    return None if command is None else command.get("cost")


def _upgrade_command(base, own, credits=None, skip=None, game_s=None):
    # 用户战略（2026-12-01）：不能只升陆军工厂——空军/机械工厂同样要升级。
    # 每类工厂先各升一座，再回头升第二座；同类内按价格和 id 排序。
    advanced_by_class: dict[str, int] = {}
    if base == "factory":
        for unit in own:
            if not getattr(unit, "building", False):
                continue
            if float(getattr(unit, "progress", 1.0)) < 1.0:
                continue
            cls = _factory_class_of(unit)
            if _factory_class_advanced(unit, cls):
                advanced_by_class[cls] = advanced_by_class.get(cls, 0) + 1
    best = None
    for unit in own:
        if not getattr(unit, "building", False):
            continue
        if float(getattr(unit, "progress", 1.0)) < 1.0:
            continue
        current = _classify_building(getattr(unit, "type", ""))
        if current is None:
            continue
        if not (current[0] == base
                or (base == "factory" and current[0] == "seafactory")):
            continue
        if skip is not None and skip(unit):
            continue
        current_tier = current[1]
        choice = _upgrade_detail(unit, base, current_tier, own=own,
                                 credits=credits, game_s=game_s)
        if choice is None:
            continue
        target_type, action, cost = choice
        if _upgrade_queued(unit, action):
            continue
        if credits is not None and cost is not None and credits < cost:
            # 买不起就别让它霸占 best 槽：先升买得起的同类，等钱够了再回头
            # （否则机械厂 4000 会永远挡住陆/空工厂的 1500~2000 升级）。
            continue
        if base == "factory":
            cls = _factory_class_of(unit)
            # 用户要求（2026-12-01）：机械工厂也要升级。机甲 T2 解锁
            # mechMinigun/Laser/Lightning 等高级线，同级同价时优先机械厂。
            class_rank = (-1 if cls == "mechfactory"
                          else _FACTORY_CLASS_PRIORITY.get(cls, 9))
            key = (current_tier,
                   advanced_by_class.get(cls, 0),
                   class_rank,
                   cost if cost is not None else 1 << 30,
                   int(unit.unit_id))
        elif base == "turret":
            # 形态轮换：先升最缺的形态，再按价格/编号。
            utility, _count = _turret_conversion_score(
                target_type, own, credits, game_s)
            key = (current_tier, utility,
                   cost if cost is not None else 1 << 30, int(unit.unit_id))
        else:
            key = (current_tier, int(unit.unit_id))
        if best is None or key < best[0]:
            best = (key, unit, target_type, action, cost)
    if best is None:
        return None
    _, unit, target_type, action, cost = best
    if credits is not None and cost is not None and credits < cost:
        # Not enough credits: let the planner fall back to a structure
        # instead of submitting a click the game will refuse.
        return None
    return {
        "kind": "upgrade",
        "target_unit_id": int(unit.unit_id),
        # A compiled factory/laser upgrade has no target type; the agent
        # accepts the current building type in that case and upgrades in place.
        "building": target_type or str(getattr(unit, "type", "") or ""),
        "action": action,
        "cost": cost,
        "x": int(unit.point.x),
        "y": int(unit.point.y),
    }


def _turret_conversion_score(target_type, own, credits, game_s):
    """炮台形态的打分：先补最缺的形态，再按现有数量轮换。

    用户反馈（2026-12-01）：炮台有多种形态（常规/火焰/火炮/闪电/防空），
    不能固定只升一种。按敌方阵容调整目标配比，让前线同时有多种塔。
    返回 ``(deficit, 已有数量)``，越小越优先。
    """
    low = str(target_type or "").lower()
    cats = _COMBAT_STATE.get("cats") or {}
    counts: dict[str, int] = {}
    for unit in own or ():
        if getattr(unit, "building", False):
            key = str(getattr(unit, "type", "") or "").lower()
            counts[key] = counts.get(key, 0) + 1
    if "flak" in low or "antiair" in low:
        family = "aa"
        if "flak" in low:
            want = 0.45 if cats.get("air", 0) >= 3 else 0.0
        else:
            want = 0.55 if cats.get("air", 0) >= 1 else 0.2
    else:
        family = "ground"
        if "flame" in low:
            want = 0.25
            if cats.get("mech", 0) >= 2:
                want += 0.1
        elif "artillery" in low:
            want = 0.25
            if cats.get("ranged", 0) >= 1 or cats.get("heavy", 0) >= 2:
                want += 0.15
        elif "lightning" in low:
            want = 0.15
            if cats.get("heavy", 0) >= 2:
                want += 0.2
        else:  # gun
            want = 0.35
    family_count = 0
    for key, value in counts.items():
        if "turret" not in key and "defence" not in key:
            continue
        is_aa = "antiair" in key or "flak" in key
        if (is_aa and family == "aa") or (not is_aa and family == "ground"):
            family_count += value
    deficit = counts.get(low, 0) - want * max(1, family_count)
    return deficit, counts.get(low, 0)


def _upgrade_detail(unit, base, current_tier, own=None, credits=None,
                    game_s=None):
    """Lowest higher-tier upgrade action available on ``unit``.

    Returns ``(target_type_or_None, action, cost_or_None)``.  Most upgrades
    name their target type; the compiled factory upgrades (land/air/sea, the
    laser defence) do not, so they are matched through the ``upgrade`` flag
    the agent now exposes and only for the factory class they belong to.
    Turrets additionally allow same-tier *conversions* (flame/artillery/
    lightning) and choose the form by :func:`_turret_conversion_score`.
    """
    best = None
    for detail in _details(unit):
        if not _available(detail):
            continue
        target_type = _target_type(detail)
        action = _action_id(detail)
        if action is None:
            continue
        cost = detail.get("cost")
        if type(cost) is not int:
            cost = None
        classified = _classify_building(target_type)
        if classified is not None and classified[0] == base:
            target_tier = classified[1]
            same_type = (str(target_type or "").lower()
                         == str(getattr(unit, "type", "") or "").lower())
            is_conversion = (base == "turret"
                             and detail.get("upgrade") is True
                             and not same_type)
            if not is_conversion and target_tier <= current_tier:
                continue
            if cost is None:
                # Older agent builds do not send a cost field; keep the
                # per-tier table as the fallback for typed upgrades.
                cost = _UPGRADE_COSTS.get((base, target_tier))
            if is_conversion:
                if credits is not None and cost is not None and credits < cost:
                    continue
                deficit, variant_count = _turret_conversion_score(
                    target_type, own, credits, game_s)
                key = (0, deficit, variant_count,
                       cost if cost is not None else 1 << 30, action)
            else:
                # Key layout must match the conversion branch element-wise:
                # tuple comparison never reaches the str at index 4 unless
                # indices 0-3 tie, and index 2/3 are ints in both branches.
                key = (0, target_tier, 0,
                       cost if cost is not None else 1 << 30, action)
            if best is None or key < best[0]:
                best = (key, target_type, action, cost)
            continue
        # No target type: the compiled factory upgrades (id 110) and the laser
        # defence upgrade (id 102) are the only null-target upgrades these
        # buildings carry.  Their cost comes from the action itself, so no
        # per-building price table is needed.
        if (target_type is None and base in ("factory", "turret")
                and detail.get("upgrade") is True):
            key = (1, current_tier + 1, action)
            if best is None or key < best[0]:
                best = (key, None, action, cost)
    if best is None:
        return None
    return best[1], best[2], best[3]


# -------------------------------------------------------------------- train
# Units that can shoot at air and ground.  The plain c_tank cannot attack
# flying units at all (``canAttackFlyingUnits: false``), so a tank-only army
# ignores the real AI's gunships and interceptors while they shred it.  When
# air is in sight, army choice "tank" trains the factory's AA-capable hull
# instead; the policy still decides *whether* to make army.
_AA_UNIT_TYPES = frozenset({"scout", "mechMissile"})
# How many AA-capable hulls to bring up once air is actually in sight.  Two,
# not three.  ``scout`` is the land factory's AA hull: 700 credits, 350 hp, and
# the only cheap factory unit that can shoot air (``rl.unit_stats``:
# scout.can_attack_air=True; hoverTank.can_attack_air=False - the old value
# was wrong and the bot spent matches building hover tanks that could not hit
# the AI's helicopters at all).  The AA towers (800 hp) are the durable answer
# while air activity persists.  ``mechMissile`` (900 credits, 500 hp, 190
# range, can_attack_air) is the mech factory's AA hull and outranges the
# scout; listing it here makes the mech factory answer air when it is idle.
_AA_MIN_WITH_AIR = 2
# Scout price fallback when ``rl.unit_stats`` has no entry; the real scout is
# 700, round up so saving never stops short.
_AA_FALLBACK_PRICE = 700.0
# Only the last stretch before the AA hull price is banked (see the
# ``saving_for_aa`` comment in ``_plan``); the army keeps spending below it.
# 300 is one tank - the balance peaks that were being eaten in match-34.
_AA_BANK_MARGIN = 300.0


def _production_choice(own) -> str:
    """Ground unit to keep producing while the army is moving.

    The macro's army action is exclusive (attack *or* produce), but real
    players do both; keep the trained 1:1 tank/artillery mix so a long
    defense does not turn the army into tanks only.

    Air in sight is handled one layer down: :func:`_train_commands` swaps one
    factory's tank order to the AA hull while the army has fewer than
    ``_AA_MIN_WITH_AIR`` of them, and leaves the other factories on this
    ground mix.
    """
    tanks = artillery = 0
    for unit in own:
        if getattr(unit, "building", False):
            continue
        kind = _classify_unit(getattr(unit, "type", ""))
        if kind == "tank":
            tanks += 1
        elif kind == "artillery":
            artillery += 1
    return "artillery" if artillery < tanks else "tank"


# One artillery per two tanks.  The policy is a tank monoculture: in show21-r36
# (match-18) produce=1 (tank) was chosen 675x and produce=2 (artillery) 160x,
# so the army peaked at 29 c_tank and 1 c_artillery.  The AI's T2 push
# (2 c_artillery + 2 mechArtillery, range 290 vs tank 130) then killed all 29
# tanks in 60 s because nothing could answer it from range.  c_artillery is the
# T1 counter at the same 290 range, so this is a composition floor like the
# extractor/land-factory floors, not a new tech path.
_ARTILLERY_PER_TANK = 0.5
_ARTILLERY_MIN_TANKS = 3


def _artillery_starved(own) -> bool:
    """True when the ground army is almost all tanks and lacks artillery."""
    tanks = artillery = 0
    for unit in own:
        if getattr(unit, "building", False):
            continue
        kind = _classify_unit(getattr(unit, "type", ""))
        if kind == "tank":
            tanks += 1
        elif kind == "artillery":
            artillery += 1
    return tanks >= _ARTILLERY_MIN_TANKS and artillery < tanks * _ARTILLERY_PER_TANK


# 用户反馈（2026-12-02）：后期陆军（主要是 T1 坦克/炮）占比过高，高级兵、
# 空军、海军太少；比例要和时间、全局经济一起走——越到后期，高级兵/海空军
# 占比越高。这里按“阶段进度” phase∈[0,1] 在开局值和后期值之间插值：
# 时间 phase_s 从 10 分钟到 60 分钟线性抬升；收入 >=40/s 起也给 phase 加权
# （全局经济越好越要求高级构成）。地面超过当时上限时，把本轮产线奖励从
# “继续堆地面”改成“补最缺且已有产线的一类”：空军走 air_mix，海/高级返回 0，
# 让补充产线（advanced/mech/sea）先花这份预算。
_COMPOSITION_MIN_ARMY = 20
_COMPOSITION_RAMP_START_S = 600.0
_COMPOSITION_RAMP_END_S = 3600.0
_COMPOSITION_INCOME_LOW = 40.0
_COMPOSITION_INCOME_HIGH = 100.0
_COMPOSITION_GROUND_CAP_EARLY = 0.85
_COMPOSITION_GROUND_CAP_LATE = 0.50
_COMPOSITION_AIR_FLOOR_EARLY = 0.05
_COMPOSITION_AIR_FLOOR_LATE = 0.27
_COMPOSITION_SEA_FLOOR_EARLY = 0.02
_COMPOSITION_SEA_FLOOR_LATE = 0.15
_COMPOSITION_ADVANCED_FLOOR_EARLY = 0.05
_COMPOSITION_ADVANCED_FLOOR_LATE = 0.35
_ADVANCED_CLASSES = {"heavy_tank", "laser_tank", "mammoth_tank",
                     "mech", "experimental"}
_COMPOSITION_DEBUG = {"s": -1e9}


def _composition_phase(game_s, income) -> float:
    """0=开局（地面为主），1=后期富局（高级兵/海空军为主）。"""
    by_time = ((float(game_s or 0.0) - _COMPOSITION_RAMP_START_S)
               / (_COMPOSITION_RAMP_END_S - _COMPOSITION_RAMP_START_S))
    by_income = ((float(income or 0.0) - _COMPOSITION_INCOME_LOW)
                 / (_COMPOSITION_INCOME_HIGH - _COMPOSITION_INCOME_LOW))
    return max(0.0, min(1.0, max(by_time, by_income)))


def _lerp(early, late, phase):
    return early + (late - early) * phase


# 用户要求（2026-12-02）：后期鼓励扩图。复用前中后期 phase，把采矿/远矿
# 判定半径从开局值放大到 1.6 倍，让后期的大军能去更远的矿点铺图。
_EXPANSION_SCALE_LATE = 0.6


def _expansion_scale(own, game_s=None):
    if game_s is None:
        game_s = float(_MAP_STATE.get("game_s", 0.0) or 0.0)
    phase = _composition_phase(game_s, _income_estimate(own))
    return 1.0 + _EXPANSION_SCALE_LATE * phase


def _composition_counts(own):
    counts = {"ground": 0, "air": 0, "sea": 0, "advanced": 0}
    for unit in own or ():
        if getattr(unit, "building", False):
            continue
        domain = _domain_group(unit)
        if domain == "air":
            counts["air"] += 1
        elif domain == "sea":
            counts["sea"] += 1
        else:
            counts["ground"] += 1
            if _produce_class_of(str(getattr(unit, "type", "") or "")) \
                    in _ADVANCED_CLASSES:
                counts["advanced"] += 1
    return counts


def _composition_balance(produce, own, enemies, *, air_threat=False,
                         game_s=0.0, income=0.0):
    """地面占比超限时，返回本轮该优先补的产线（5=air_mix，0=补充产线）。

    阈值随时间/收入抬升：后期和富局要求更高的空军/海军/高级兵占比。
    """
    counts = _composition_counts(own)
    total = sum(counts.values())
    if total < _COMPOSITION_MIN_ARMY:
        return produce
    phase = _composition_phase(game_s, income)
    ground_cap = _lerp(_COMPOSITION_GROUND_CAP_EARLY,
                       _COMPOSITION_GROUND_CAP_LATE, phase)
    air_floor = _lerp(_COMPOSITION_AIR_FLOOR_EARLY,
                      _COMPOSITION_AIR_FLOOR_LATE, phase)
    sea_floor = _lerp(_COMPOSITION_SEA_FLOOR_EARLY,
                      _COMPOSITION_SEA_FLOOR_LATE, phase)
    advanced_floor = _lerp(_COMPOSITION_ADVANCED_FLOOR_EARLY,
                           _COMPOSITION_ADVANCED_FLOOR_LATE, phase)
    ground_share = counts["ground"] / total
    if ground_share <= ground_cap:
        return produce
    enemy_air = sum(1 for unit in enemies or ()
                    if not getattr(unit, "building", False)
                    and _domain_group(unit) == "air")
    enemy_sea = sum(1 for unit in enemies or ()
                    if not getattr(unit, "building", False)
                    and _domain_group(unit) == "sea")
    gaps = []
    air_gap = air_floor - counts["air"] / total
    if air_gap > 0 and _idle_factory_present(own, "airfactory"):
        gaps.append((air_gap + (0.05 if air_threat or enemy_air else 0.0), 5))
    if _idle_factory_present(own, "seafactory"):
        sea_gap = sea_floor - counts["sea"] / total
        if sea_gap > 0:
            gaps.append((sea_gap + (0.05 if enemy_sea >= 4 else 0.0), 0))
    advanced_gap = advanced_floor - counts["advanced"] / total
    if advanced_gap > 0 and (_upgraded_factory_present(own)
                             or _idle_factory_present(own, "mechfactory")):
        gaps.append((advanced_gap, 0))
    gaps.sort(key=lambda item: item[0], reverse=True)
    target = gaps[0][1] if gaps else None
    now = float(game_s or 0.0)
    if now - float(_COMPOSITION_DEBUG.get("s", -1e9)) >= 1000.0:
        _COMPOSITION_DEBUG["s"] = now
        print(f"composition t={now:.0f} phase={phase:.2f} "
              f"ground={counts['ground']}/{total} air={counts['air']} "
              f"sea={counts['sea']} advanced={counts['advanced']} "
              f"cap={ground_cap:.2f} air_floor={air_floor:.2f} "
              f"sea_floor={sea_floor:.2f} adv_floor={advanced_floor:.2f} "
              f"target={target}", flush=True)
    return produce if target is None else target


def _mech_mix_detail(unit, own, budget=None):
    """机甲厂按“缺哪种补哪种”选一个机甲兵种（不再永远 mechGun）。"""
    if _factory_reserved(unit):
        return None
    mech_counts: dict[str, int] = {}
    for other in own:
        if getattr(other, "building", False):
            continue
        kind = str(getattr(other, "type", "") or "").lower()
        if kind:
            mech_counts[kind] = mech_counts.get(kind, 0) + 1
    best = None
    detail = None
    for candidate in _details(unit):
        if not candidate.get("produces_unit"):
            continue
        if not _available(candidate):
            continue
        if _action_id(candidate) is None:
            continue
        target = _target_type(candidate) or ""
        low = target.lower()
        if _produce_class_of(target) != "mech":
            continue
        if any(word in low for word in ("builder", "engineer", "bunker")):
            continue
        if not _affordable(candidate, budget):
            continue
        score = (_counter_bonus(low), mech_counts.get(low, 0),
                 _detail_cost(candidate) or 0.0)
        if best is None or score < best:
            best = score
            detail = candidate
    return detail


def _train_commands(unit_class, own, air_threat=False, enemy_air=0,
                    budget=None, chosen=None):
    commands: list[dict[str, Any]] = []
    # One factory covers the AA gap, the rest keep the ground mix.  Swapping
    # *every* factory to the hover tank is how 1v1zq ended up with a 3-hull
    # army and no tanks at 175 s.
    aa_gap = 0
    if air_threat:
        # Scale the AA target with the size of the visible air fleet.  A flat
        # floor of two counted three scouts as "enough" while six aircraft
        # (three gunships + three interceptors) shredded 24 T1 tanks at
        # show19-r34 t=427: the whole army melted 28->5 in 40 s because the
        # tanks cannot shoot air at all.  One AA hull per visible aircraft
        # (never fewer than ``_AA_MIN_WITH_AIR``) keeps the ratio sane.
        target_aa = max(_AA_MIN_WITH_AIR, enemy_air)
        aa_gap = max(0, target_aa - _aa_unit_count(own))
    for unit in sorted(own, key=lambda item: int(item.unit_id)):
        if not getattr(unit, "building", False):
            continue
        if "Factory" not in getattr(unit, "type", ""):
            continue
        if float(getattr(unit, "progress", 1.0)) < 1.0:
            continue
        queue = getattr(unit, "production_queue", ()) or ()
        if len(queue) != 0:
            continue
        detail = None
        # Swap any *ground* factory to the AA hull while the screen is short,
        # not just the "tank" class.  During show19-r34 the ground mix was
        # artillery-heavy (``_production_choice`` answers "artillery" once
        # tanks outnumber artillery), so keying the swap on ``unit_class ==
        # "tank"`` meant most decisions never produced AA and the screen
        # stayed at three scouts against six aircraft.
        if air_threat and aa_gap > 0 and unit_class != "air":
            detail = _produce_type(unit, _AA_UNIT_TYPES)
            if detail is not None and not _affordable(detail, budget):
                detail = None
            elif detail is not None:
                aa_gap = 0  # one factory per decision; the next re-plans
        if detail is None:
            detail = _produce_detail(unit, unit_class)
            if not _affordable(detail, budget):
                detail = None
        if detail is None and unit_class != "mech":
            # A mech factory offers none of the tank/artillery/scout actions;
            # without this it idles through every ordinary ground order while
            # the head only votes "mech" on a fraction of decisions.  Use the
            # same diversity scoring as the mech branch instead of "cheapest"
            # (which was mechGun every time: 213 orders in show49).
            detail = _mech_mix_detail(unit, own, budget)
            if detail is None:
                detail = _produce_detail(unit, "mech")
                if not _affordable(detail, budget):
                    detail = None
        if detail is None:
            continue
        action = _action_id(detail)
        unit_type = _target_type(detail)
        if action is None or unit_type is None:
            continue
        # The game charges the full price at queue time and silently drops an
        # order the bank cannot pay for at that instant (match-33: every
        # mechGun order at 236-460 credits sat at queue 0 until the receipt
        # expired "acceptance_unconfirmed"; artillery orders at 282-884 failed
        # the same way).  ``budget`` is a one-cell list threaded through every
        # production call of the decision, so the factories spend the same
        # balance in the order the commands land.  ``chosen`` suppresses the
        # duplicate hull the mech fallback emits twice (air + tank branches).
        key = (int(unit.unit_id), unit_type)
        if chosen is not None and key in chosen:
            continue
        commands.append({
            "kind": "train",
            "factory": int(unit.unit_id),
            "unit_type": unit_type,
            "action": action,
        })
        if chosen is not None:
            chosen.add(key)
        cost = _detail_cost(detail)
        if cost is not None and budget is not None:
            budget[0] -= cost
    return commands


_EXPERIMENTAL_FACTORY_NEEDLE = "experimentallandfactory"
_EXP_DEBUG = {"s": -1e9}

# 用户要求（2026-12-02）：实验工厂不能只出最便宜的那一种。实验坦克 14k
# 是主力，悬浮坦克过水，空投舰对空/运兵，蜘蛛 70k 是攻坚；按缺额轮换。
_EXPERIMENTAL_ROLE_SHARES = {"tank": 2, "hover": 1, "air": 1, "heavy": 1}


def _experimental_role_of(kind) -> str | None:
    low = str(kind or "").lower()
    if "experimental" not in low:
        return None
    if "hover" in low:
        return "hover"
    if "spider" in low:
        return "heavy"
    if "dropship" in low or "gunship" in low or "carrier" in low:
        return "air"
    return "tank"


def _experimental_train_commands(own, budget, chosen, water=False):
    """实验工厂出货：单价 14k 起，只花产线剩下的预算。

    用户要求（2026-12-02）：实验工厂建好后要学会用，且按兵种缺额轮换，
    不是永远出同一辆最便宜的实验坦克。
    """
    counts = {role: 0 for role in _EXPERIMENTAL_ROLE_SHARES}
    for mobile in own or ():
        if getattr(mobile, "building", False):
            continue
        role = _experimental_role_of(getattr(mobile, "type", ""))
        if role in counts:
            counts[role] += 1
    shares = dict(_EXPERIMENTAL_ROLE_SHARES)
    if water:
        shares["hover"] += 2
    commands: list[dict[str, Any]] = []
    for unit in sorted(own, key=lambda item: int(item.unit_id)):
        if not getattr(unit, "building", False):
            continue
        if _EXPERIMENTAL_FACTORY_NEEDLE not in str(
                getattr(unit, "type", "")).lower():
            continue
        if float(getattr(unit, "progress", 1.0)) < 1.0:
            continue
        if getattr(unit, "production_queue", ()) or ():
            continue
        wanted = _pick_sea_role(counts, shares)
        options = []
        for detail in _details(unit):
            if not detail.get("produces_unit") or not _available(detail):
                continue
            if _action_id(detail) is None:
                continue
            cost = _detail_cost(detail)
            if cost is None or not _affordable(detail, budget):
                continue
            target = _target_type(detail)
            target_role = _experimental_role_of(target)
            # 实验工厂的建造菜单里也有普通建造者（combatEngineer 3500），
            # 别把配额定为“最便宜”就全变成补建造者。
            if target_role is None:
                continue
            low = str(target or "").lower()
            role_rank = 0 if target_role == wanted else 1
            hover_rank = 0 if ("hover" in low) == bool(water) else 1
            options.append((role_rank, hover_rank, _counter_bonus(target),
                            cost, detail, target_role))
        if not options:
            continue
        *_, cost, detail, target_role = min(options, key=lambda item: item[:4])
        unit_type = _target_type(detail)
        action = _action_id(detail)
        if unit_type is None or action is None:
            continue
        key = (int(unit.unit_id), unit_type)
        if chosen is not None and key in chosen:
            continue
        commands.append({
            "kind": "train",
            "factory": int(unit.unit_id),
            "unit_type": unit_type,
            "action": action,
        })
        if chosen is not None:
            chosen.add(key)
        if target_role in counts:
            counts[target_role] += 1
        budget[0] -= cost
        now = float(_MAP_STATE.get("game_s", 0.0) or 0.0)
        if now - float(_EXP_DEBUG.get("s", -1e9)) >= 1000.0:
            _EXP_DEBUG["s"] = now
            print(f"exp-produce t={now:.0f} unit={unit_type} "
                  f"water={water} cost={cost:.0f}", flush=True)
        break
    return commands


# 海军配比：线列（炮艇）主力，导弹舰补远程，防空舰回应空袭，重舰/潜艇
# 按敌方水面规模加码。目标是每组都有货，而不是像旧逻辑那样只有一种。
_SEA_ROLE_SHARES = {
    "line": 3, "ranged": 2, "aa": 1, "heavy": 1, "sub": 1,
}


def _sea_role_of(kind) -> str | None:
    low = str(kind or "").lower()
    if "carrier" in low:
        return "carrier"
    if "aaship" in low or "antiair" in low:
        return "aa"
    if "battleship" in low:
        return "heavy"
    if "missileship" in low:
        return "ranged"
    # lightSub 的 type 是 "lightSub"（不含 "submarine"），之前永远归为
    # None，海工厂的 sub 配比从未真正出过潜艇；AI 用 9 个 lightSub 在
    # 岸线点名矿场，自己的炮艇又打不到水下目标。
    if "sub" in low:
        return "sub"
    if "gunboat" in low or "hovercraft" in low:
        return "line"
    return None


def _enemy_water_count(enemies) -> int:
    return sum(1 for unit in enemies or ()
               if not getattr(unit, "building", False)
               and _domain_group(unit) == "sea")


def _sea_produce_detail(unit, role):
    """Sea factory action for one role; cheapest available hull."""
    if _factory_reserved(unit):
        return None
    best = None
    best_cost = None
    for detail in _details(unit):
        if not _available(detail) or not detail.get("produces_unit"):
            continue
        target = _target_type(detail)
        if _action_id(detail) is None:
            continue
        if role is not None and _sea_role_of(target) != role:
            continue
        cost = _detail_cost(detail) or 0.0
        if best is None or cost < best_cost:
            best, best_cost = detail, cost
    return best


def _pick_sea_role(counts, shares) -> str | None:
    """缺得最多的角色（count/share 最小），保证混编而不是单一船型。"""
    best = None
    for role, share in shares.items():
        if share <= 0:
            continue
        score = counts.get(role, 0) / float(share)
        if best is None or score < best[0]:
            best = (score, role)
    return best[1] if best else None


def _sea_train_commands(own, budget, chosen, water_threat=0,
                        air_threat=False):
    """海工厂按敌方构成和自身配比出兵（不是只造炮艇）。"""
    counts = {role: 0 for role in _SEA_ROLE_SHARES}
    count_all = 0
    for unit in own or ():
        if getattr(unit, "building", False):
            continue
        if _domain_group(unit) != "sea":
            continue
        role = _sea_role_of(getattr(unit, "type", ""))
        if role in counts:
            counts[role] += 1
        count_all += 1
    shares = dict(_SEA_ROLE_SHARES)
    if air_threat:
        shares["aa"] += 2
    if water_threat > 0:
        shares["heavy"] += 1
        shares["sub"] += 1
    if count_all >= 8 and water_threat == 0:
        # 地图上没有敌方海军时不必无限扩军，保持一支能护航的规模。
        shares = {role: share for role, share in shares.items()
                  if counts.get(role, 0) / float(share) < 2.0}
    commands: list[dict[str, Any]] = []
    for unit in sorted(own or (), key=lambda item: int(item.unit_id)):
        if not getattr(unit, "building", False):
            continue
        if "seafactory" not in str(getattr(unit, "type", "")).lower():
            continue
        if float(getattr(unit, "progress", 1.0)) < 1.0:
            continue
        if len(getattr(unit, "production_queue", ()) or ()) != 0:
            continue
        role = _pick_sea_role(counts, shares)
        detail = _sea_produce_detail(unit, role)
        if detail is None:
            for fallback in ("line", "ranged", "aa", "heavy", "sub",
                             "carrier", None):
                detail = _sea_produce_detail(unit, fallback)
                if detail is not None:
                    role = fallback
                    break
        if detail is None or not _affordable(detail, budget):
            continue
        action = _action_id(detail)
        unit_type = _target_type(detail)
        if action is None or unit_type is None:
            continue
        key = (int(unit.unit_id), unit_type)
        if chosen is not None and key in chosen:
            continue
        commands.append({
            "kind": "train",
            "factory": int(unit.unit_id),
            "unit_type": unit_type,
            "action": action,
        })
        if chosen is not None:
            chosen.add(key)
        if role in counts:
            counts[role] += 1
        cost = _detail_cost(detail)
        if cost is not None and budget is not None:
            budget[0] -= cost
    return commands


def _air_train_commands(own, budget, chosen, air_threat, enemy_air,
                       enemy_ground, game_s, enemy_aa=0):
    """按 roles.next_air_role 的结论逐工厂出飞机（制空/对地/运输）。"""
    priority = {
        "air_air": ("c_interceptor",),
        # $250/50hp 的 lightGunship 是纯送：match-13 一局 127 单全变废铁，
        # 把矿/工厂升级的钱吃光。T1 机场只出扛得住的直升机（700）。
        "air_ground": ("c_helicopter",),
        "air_transport": ("dropship",),
    }
    # 用户要求（2026-12-01）：二级机场就产二级机种，贵也造；不回落到 T1。
    # gunShip 只能对地，放进 air_air 会让“制空”份额实际产对地机，永远
    # 凑不出拦截机。各角色只列真正符合该角色的机种。
    advanced_priority = {
        "air_air": ("heavyinterceptor", "c_interceptor", "aabeamgunship"),
        "air_ground": ("c_amphibiousjet", "bomber", "missileairship",
                       "gunship", "c_helicopter", "helicopter"),
        "air_transport": ("dropship",),
    }
    counts = roles.army_role_counts(
        str(getattr(u, "type", "")) for u in own
        if not getattr(u, "building", False)
        and getattr(u, "domain", "") == "air")
    # 用户反馈（2026-12-01）：空军别清一色对地机，要造点别的。始终保留
    # 制空/运输份额，按现有数量补最缺的角色；有敌机时制空份额更高。
    if _water_attack_active(game_s):
        # 隔水清剿：目标只有空军够得着，战斗机/运输机帮不上忙。
        shares = {"air_air": 0.05, "air_ground": 0.90, "air_transport": 0.05}
    elif enemy_air > 0:
        shares = {"air_air": 0.55, "air_ground": 0.35, "air_transport": 0.10}
    elif enemy_aa >= 3:
        # 防空成排又没有敌机：战斗机换不掉塔，份额让给对地机（孤岛清剿）。
        shares = {"air_air": 0.15, "air_ground": 0.80, "air_transport": 0.05}
    else:
        shares = {"air_air": 0.30, "air_ground": 0.60, "air_transport": 0.10}
    role_counts = {name: counts.get(name, 0) for name in shares}
    total_air = sum(role_counts.values())
    share_order = list(shares)

    def _needed_role():
        return max(shares, key=lambda name: (
            shares[name] * (total_air + 1) - role_counts.get(name, 0),
            -share_order.index(name)))
    type_counts: dict[str, int] = {}
    for other in own:
        if getattr(other, "building", False):
            continue
        kind = str(getattr(other, "type", "") or "").lower()
        if kind:
            type_counts[kind] = type_counts.get(kind, 0) + 1
    commands: list[dict[str, Any]] = []
    for unit in sorted(own, key=lambda item: int(item.unit_id)):
        if not getattr(unit, "building", False):
            continue
        if "airfactory" not in str(getattr(unit, "type", "")).lower():
            continue
        if float(getattr(unit, "progress", 1.0)) < 1.0:
            continue
        if _factory_reserved(unit):
            continue
        if getattr(unit, "production_queue", ()) or ():
            continue
        advanced = _factory_class_advanced(unit, "airfactory")
        # 敌方防空成排时，T1 轻型对地机就是白送：show51 的 lightGunship
        # ($250/50hp) 657 次订单全撞在 6 座 T2 防空塔上，连制造器的钱都
        # 被吃光。没有空中威胁时让 T1 机场先歇着，预算留给地面与经济。
        if (not advanced and not air_threat and enemy_air == 0
                and enemy_aa >= 3):
            continue
        role = _needed_role()
        wanted = (advanced_priority if advanced else priority).get(role, ())
        detail = None
        best: tuple[int, int, float] | None = None
        for order, want in enumerate(wanted):
            for candidate in _details(unit):
                if not candidate.get("produces_unit"):
                    continue
                if not _available(candidate):
                    continue
                if _action_id(candidate) is None:
                    continue
                target = (_target_type(candidate) or "").lower()
                if target != want:
                    continue
                # 敌方有防空时 $250/50hp 的 lightGunship 就是送人头：
                # show51 整局 942 单全被防空塔打光，连制造器的钱都吃没了。
                # T1 机场只出扛得住的（600+），攒不够就等，钱留给地面。
                cost = _detail_cost(candidate) or 0.0
                if (not advanced and role == "air_ground"
                        and enemy_aa >= 1 and cost < 500.0):
                    continue
                if not _affordable(candidate, budget):
                    continue
                # 用户要求：二级兵种也要搭配，同角色内按敌方阵容克制分、
                # 再按现有数量轮换，不再固定第一项（此前对地永远只出 gunShip）。
                score = (_counter_bonus(target), type_counts.get(target, 0),
                         order, _detail_cost(candidate) or 0.0)
                if best is None or score < best:
                    best = score
                    detail = candidate
        if detail is None:
            if advanced:
                # An upgraded factory stays on upgraded hulls: never fall back
                # to lightGunship/c_interceptor/c_helicopter.  也只在当前
                # 角色内兜底，否则“制空”份额会拿 gunShip 凑数，机队仍然单一。
                for candidate in _details(unit):
                    if not candidate.get("produces_unit"):
                        continue
                    if not _available(candidate):
                        continue
                    if _action_id(candidate) is None:
                        continue
                    candidate_type = (_target_type(candidate) or "").lower()
                    if candidate_type not in _ADVANCED_AIR_HULLS:
                        continue
                    if roles.unit_role(candidate_type) != role:
                        continue
                    if not _affordable(candidate, budget):
                        continue
                    detail = candidate
                    break
            else:
                # 兜底只许在本角色清单里挑（此前用 _produce_detail(unit,"air")
                # 直接取最便宜的机体，match-14 因此下了 77 单 lightGunship，
                # 把经济吃光）。清单里没有能负担的就等，钱留给地面/经济。
                for want in wanted:
                    for candidate in _details(unit):
                        if not candidate.get("produces_unit"):
                            continue
                        if not _available(candidate):
                            continue
                        if _action_id(candidate) is None:
                            continue
                        if (_target_type(candidate) or "").lower() != want:
                            continue
                        if not _affordable(candidate, budget):
                            continue
                        detail = candidate
                        break
                    if detail is not None:
                        break
        if detail is None:
            continue
        action = _action_id(detail)
        unit_type = _target_type(detail)
        if action is None or unit_type is None:
            continue
        key = (int(unit.unit_id), unit_type)
        if chosen is not None and key in chosen:
            continue
        commands.append({
            "kind": "train",
            "factory": int(unit.unit_id),
            "unit_type": unit_type,
            "action": action,
        })
        if chosen is not None:
            chosen.add(key)
        cost = _detail_cost(detail)
        if cost is not None and budget is not None:
            budget[0] -= cost
        actual = roles.unit_role(unit_type)
        if actual in role_counts:
            role_counts[actual] += 1
        total_air += 1
    return commands


def _role_train_commands(own, role, budget, chosen, air_threat, enemy_air):
    """让每座能造该角色的工厂各出一台，返回 train 命令列表。"""
    commands: list[dict[str, Any]] = []
    for unit in sorted(own, key=lambda item: int(item.unit_id)):
        if not getattr(unit, "building", False):
            continue
        if getattr(unit, "domain", "") != "build":
            continue
        if "airfactory" in str(getattr(unit, "type", "")).lower():
            continue
        if float(getattr(unit, "progress", 1.0)) < 1.0:
            continue
        if getattr(unit, "production_queue", ()) or ():
            continue
        detail = None
        best_score = None
        for candidate in _details(unit):
            if not candidate.get("produces_unit"):
                continue
            if not _available(candidate):
                continue
            if _action_id(candidate) is None:
                continue
            target = _target_type(candidate) or ""
            if roles.unit_role(target) != role:
                continue
            if not _affordable(candidate, budget):
                continue
            if chosen is not None and (
                    int(unit.unit_id), _target_type(candidate)) in chosen:
                continue
            score = (_counter_bonus(target),
                     _detail_cost(candidate) or 0.0)
            if best_score is None or score < best_score:
                best_score = score
                detail = candidate
        if detail is None:
            continue
        unit_type = _target_type(detail)
        action = _action_id(detail)
        key = (int(unit.unit_id), unit_type)
        commands.append({
            "kind": "train",
            "factory": int(unit.unit_id),
            "unit_type": unit_type,
            "action": action,
        })
        if chosen is not None:
            chosen.add(key)
        cost = _detail_cost(detail)
        if cost is not None and budget is not None:
            budget[0] -= cost
        break
    return commands


def _has_advanced_actions(unit) -> bool:
    """工厂的 action_details 里是否已开放任一 T2 兵种（类型名可能没变）。"""
    names = {
        "c_lasertank", "lasertank", "plasmatank",
        "heavytank", "heavyhovertank", "c_mammothtank", "mammothtank",
        "heavyartillery", "missiletank",
    }
    for detail in _details(unit):
        if not detail.get("produces_unit") or not _available(detail):
            continue
        if (_target_type(detail) or "").lower() in names:
            return True
    return False


def _has_mech_actions(unit) -> bool:
    """机械工厂是否开放机甲产线（T1 mechGun 也算，机械厂本身就是兵线）。"""
    for detail in _details(unit):
        if not detail.get("produces_unit") or not _available(detail):
            continue
        if "mech" in (_target_type(detail) or "").lower():
            return True
    return False


def _advanced_train_commands(own, budget, chosen, counter=()):
    """高级工厂混编：按目标配比轮转全部已解锁的 T2/T3 兵种。

    用户反馈（2026-12-01）：二级兵种仍然太少。按组的目标占比衡量缺口，
    哪个组低于配比就先补哪个，而不是只看“组内数量之和”——后者让 800 的
    heavyTank 永远压过 3900 的猛犸和 2500+ 的远程车；价格只在同分时决胜。
    """
    groups = (
        ("line", ("heavytank", "heavyhovertank", "plasmatank"), 0.30),
        ("laser", ("c_lasertank", "lasertank"), 0.16),
        ("mammoth", ("c_mammothtank", "mammothtank"), 0.10),
        ("ranged", ("heavyartillery", "missiletank"), 0.20),
        # 用户要求：T2 机械厂也要出二级兵并混编，不能一直只产 mechGun。
        ("mech_line", ("mechgun", "mechminigun", "mechlaser",
                       "mechlightning"), 0.14),
        ("mech_aa", ("mechmissile", "mechheavymissile"), 0.05),
        ("mech_artillery", ("mechartillery", "mechflame"), 0.05),
    )
    counts: dict[str, int] = {}
    for unit in own:
        if getattr(unit, "building", False):
            continue
        key = str(getattr(unit, "type", "") or "").lower()
        if key:
            counts[key] = counts.get(key, 0) + 1
    for item in chosen or ():
        if not isinstance(item, tuple) or len(item) != 2:
            continue
        key = str(item[1] or "").lower()
        if key:
            counts[key] = counts.get(key, 0) + 1
    total = sum(counts.values())
    group_counts = {
        name: sum(counts.get(kind, 0) for kind in kinds)
        for name, kinds, _share in groups
    }

    commands: list[dict[str, Any]] = []
    for unit in sorted(own, key=lambda item: int(item.unit_id)):
        if not getattr(unit, "building", False):
            continue
        if getattr(unit, "domain", "") != "build":
            continue
        if "airfactory" in str(getattr(unit, "type", "")).lower():
            continue
        if float(getattr(unit, "progress", 1.0)) < 1.0:
            continue
        if _factory_reserved(unit):
            continue
        if getattr(unit, "production_queue", ()) or ():
            continue
        if not (_factory_is_advanced(unit) or _has_advanced_actions(unit)):
            continue
        available: dict[str, list[Any]] = {}
        for detail in _details(unit):
            if not detail.get("produces_unit"):
                continue
            if not _available(detail):
                continue
            if _action_id(detail) is None:
                continue
            target = (_target_type(detail) or "").lower()
            for name, kinds, _share in groups:
                if target in kinds:
                    available.setdefault(name, []).append(detail)
                    break
        detail = None
        best: tuple | None = None
        for name, kinds, share in groups:
            candidates = available.get(name, ())
            if not candidates:
                continue
            deficit = group_counts.get(name, 0) - share * max(1, total)
            for candidate in candidates:
                if not _affordable(candidate, budget):
                    continue
                unit_type = _target_type(candidate)
                if unit_type is None:
                    continue
                key = (int(unit.unit_id), unit_type)
                if chosen is not None and key in chosen:
                    continue
                # 先按敌方阵容克制，再按组配比缺口，最后按型号数量/价格。
                score = (_counter_bonus(unit_type),
                         deficit,
                         counts.get(unit_type.lower(), 0),
                         _detail_cost(candidate) or 0.0)
                if best is None or score < best:
                    best = score
                    detail = candidate
        if detail is None:
            continue
        unit_type = _target_type(detail)
        action = _action_id(detail)
        key = (int(unit.unit_id), unit_type)
        commands.append({
            "kind": "train",
            "factory": int(unit.unit_id),
            "unit_type": unit_type,
            "action": action,
        })
        if chosen is not None:
            chosen.add(key)
        cost = _detail_cost(detail)
        if cost is not None and budget is not None:
            budget[0] -= cost
        low = unit_type.lower()
        counts[low] = counts.get(low, 0) + 1
        total += 1
        for name, kinds, _share in groups:
            if low in kinds:
                group_counts[name] = group_counts.get(name, 0) + 1
                break
    return commands


def _enemy_categories(enemies):
    """可见敌军按威胁类型计数：空中/重甲/远程/机甲/水军/杂兵。"""
    cats = {"air": 0, "heavy": 0, "ranged": 0, "mech": 0, "water": 0}
    for unit in enemies or ():
        if getattr(unit, "building", False):
            continue
        kind = str(getattr(unit, "type", "") or "").lower()
        domain = str(getattr(unit, "domain", "") or "").lower()
        stats = unit_stats.lookup(kind)
        if domain == "air" or any(word in kind for word in (
                "interceptor", "gunship", "helicopter", "bomber", "jet",
                "airship", "drone")):
            cats["air"] += 1
            continue
        if domain == "water":
            cats["water"] += 1
            continue
        if "mech" in kind:
            cats["mech"] += 1
        if ("artillery" in kind or "missile" in kind
                or (stats is not None and stats.attack_range >= 280)):
            cats["ranged"] += 1
        if (any(word in kind for word in
                ("heavy", "mammoth", "plasma", "laser"))
                or (stats is not None and stats.hp >= 1000)):
            cats["heavy"] += 1
    return cats


def _note_enemy_composition(enemies, game_s):
    """记录可见敌方阵容（按威胁类别），10 分钟减半衰减。

    可见时用当前视野；全部躲进迷雾后返回记忆里的构成，让产线继续反制，
    而不是退回单一坦克。每个决策调用一次。
    """
    now = float(game_s or 0.0)
    last = float(_ENEMY_MEMORY.get("seen_s", -1e9))
    store = _ENEMY_MEMORY.setdefault("cats", {})
    if last > -1e8 and now > last:
        factor = 0.5 ** ((now - last) / _ENEMY_MEMORY_HALF_LIFE_S)
        for key in list(store):
            store[key] = float(store[key]) * factor
    _ENEMY_MEMORY["seen_s"] = now
    cats = _enemy_categories(enemies)
    if any(cats.values()):
        for key, count in cats.items():
            if count:
                store[key] = min(_ENEMY_MEMORY_CAP,
                                 float(store.get(key, 0.0)) + count)
        return cats
    return {key: int(round(float(value))) for key, value in store.items()}


def _counter_bonus(target, cats=None):
    """单个兵种对当前敌方阵容的克制加权（越小越优先）。

    用户要求（2026-12-01）：所有生产设施都按对方阵容/己方搭配出兵。
    未显式传入时使用本决策开头的 ``_COMBAT_STATE`` 画像。
    """
    if cats is None:
        cats = _COMBAT_STATE.get("cats") or {}
    low = str(target or "").lower()
    stats = unit_stats.lookup(low)
    bonus = 0
    if cats.get("air", 0) >= 2:
        if stats is not None and stats.can_attack_air:
            bonus -= 3
        elif stats is not None and low and not stats.can_attack_air:
            bonus += 1
    if cats.get("heavy", 0) >= 2 and any(word in low for word in (
            "laser", "plasma", "mammoth", "heavyartillery", "missiletank",
            "mechlaser", "mechminigun", "mechheavymissile")):
        bonus -= 2
    if cats.get("ranged", 0) >= 1 and stats is not None \
            and stats.attack_range >= 280:
        bonus -= 1
    if cats.get("mech", 0) >= 2 and stats is not None \
            and stats.attack_range >= 250:
        bonus -= 1
    if cats.get("water", 0) >= 1 and any(word in low for word in (
            "bomber", "gunship", "amphibiousjet", "missileairship",
            "heavyartillery", "missiletank")):
        bonus -= 2
    return bonus


def _counter_groups(enemies, own):
    """粗粒度组加权：对空/反重甲/反远程/反机甲。

    视野里没有敌人时用本局学到的阵容记忆（``_ENEMY_MEMORY``）。
    """
    cats = _enemy_categories(enemies)
    if not any(not getattr(unit, "building", False)
               for unit in (enemies or ())):
        memory = _ENEMY_MEMORY.get("cats") or {}
        cats = {key: int(round(float(memory.get(key, 0.0))))
                for key in cats}
    groups: list[str] = []
    if cats["air"] >= 2:
        groups.append("mech_aa")
    if cats["ranged"] >= 1:
        groups.append("ranged")
    if cats["heavy"] >= 2:
        groups.append("laser")
    if cats["mech"] >= 2:
        groups.extend(["ranged", "laser"])
    return groups


def _ground_train_commands(own, game_s, credits, base_class, air_threat,
                           enemy_air, budget, chosen, enemies=None):
    """按时间阶梯产地面兵：T2 工厂后先出高级兵，后期不再产 T1。

    用户战略（2026-12-01）：战场后期用高级兵种，低级兵种不该全程挤占产线。
    早期/没升工厂时保持原来的 base_class 混编。
    """
    advanced = (
        _upgraded_factory_present(own)
        or any(getattr(u, "building", False) and _has_advanced_actions(u)
               for u in own))
    late = bool(advanced and game_s >= _ADVANCED_ONLY_S)
    # 只要工厂已升级就混编高级兵；买不起由 budget/_affordable 逐条拦下。
    advanced_active = advanced
    trains = []
    if advanced_active:
        trains += _advanced_train_commands(
            own, budget, chosen, counter=_counter_groups(enemies, own))
    if not late:
        # T1 factories still fill the base_class mix; when the advanced mix is
        # on, factories that expose T2 actions must not fall back to T1 hulls.
        fallback_own = own
        if advanced_active:
            fallback_own = [
                u for u in own
                if not (getattr(u, "building", False)
                        and (_factory_is_advanced(u)
                             or _has_advanced_actions(u)))]
        counts = roles.army_role_counts(
            str(getattr(u, "type", "")) for u in fallback_own
            if not getattr(u, "building", False)
            and getattr(u, "domain", "") != "build")
        role = roles.next_ground_role(
            counts, game_s=game_s, air_threat=air_threat,
            enemy_air=enemy_air, advanced=advanced)
        role_trains = _role_train_commands(fallback_own, role, budget, chosen,
                                           air_threat, enemy_air)
        if not role_trains:
            role_trains = _train_commands(base_class, fallback_own,
                                          air_threat=air_threat,
                                          enemy_air=enemy_air, budget=budget,
                                          chosen=chosen)
            if not role_trains and base_class == "artillery":
                # No factory offers artillery (e.g. only an air/mech factory):
                # keep it busy on tanks instead of idling.
                role_trains = _train_commands("tank", fallback_own,
                                              air_threat=air_threat,
                                              enemy_air=enemy_air,
                                              budget=budget, chosen=chosen)
        trains += role_trains
    return trains


def _detail_cost(detail) -> float | None:
    """Unit price carried by a production action detail, when reported."""
    cost = detail.get("cost")
    if isinstance(cost, (int, float)) and cost > 0:
        return float(cost)
    return None


def _affordable(detail, budget) -> bool:
    """True when the production action fits the remaining credit budget."""
    if detail is None:
        return False
    if budget is None:
        return True
    cost = _detail_cost(detail)
    return cost is None or cost <= budget[0]


def _produce_class_of(kind) -> str | None:
    """Production class of a buildable unit, matching ``PRODUCE_NAMES``."""
    low = str(kind or "").lower()
    if "mammoth" in low or "megatank" in low:
        return "mammoth_tank"
    if "lasertank" in low or "plasma" in low:
        return "laser_tank"
    if "experimental" in low:
        return "experimental"
    if "mech" in low:
        return "mech"
    if "heavytank" in low or "heavyhovertank" in low or "tankdestroyer" in low:
        return "heavy_tank"
    return _classify_unit(kind)


def _produce_detail(unit, unit_class):
    """同类兵种里按敌方阵容克制分挑一个，而不是永远取列表第一项。"""
    if _factory_reserved(unit):
        return None
    best = None
    best_score = None
    for detail in _details(unit):
        if not _available(detail):
            continue
        if not detail.get("produces_unit"):
            continue
        target = _target_type(detail)
        if _produce_class_of(target) != unit_class:
            continue
        if _action_id(detail) is None:
            continue
        score = (_counter_bonus(target), _detail_cost(detail) or 0.0)
        if best_score is None or score < best_score:
            best_score = score
            best = detail
    return best


def _produce_type(unit, types):
    """First available production action whose target type is in ``types``."""
    for detail in _details(unit):
        if not _available(detail):
            continue
        if not detail.get("produces_unit"):
            continue
        if _target_type(detail) not in types:
            continue
        if _action_id(detail) is not None:
            return detail
    return None


def _aa_unit_count(own) -> int:
    """Own mobile units that can shoot at air (or are being produced)."""
    count = 0
    for unit in own:
        if getattr(unit, "building", False):
            for item in getattr(unit, "production_queue", ()) or ():
                if not isinstance(item, Mapping):
                    continue
                kind = _target_type(item) or item.get("unit_type")
                if kind in _AA_UNIT_TYPES:
                    count += 1
            continue
        if getattr(unit, "type", None) in _AA_UNIT_TYPES:
            count += 1
    return count


def _aa_price(own):
    """Credits needed for the AA hull our factories can build, else ``None``.

    Mirrors ``_aa_production``: the first idle factory in id order is the one
    the order would come from, so its hull price is the one to bank for.  An
    idle mech factory listing mechMissile (900) next to a land factory's scout
    (700) must not make the bank overshoot the scout, and a busy land factory
    must not make it undershoot the mechMissile the mech factory would sell.
    """
    best = None
    for unit in sorted(own, key=lambda item: int(item.unit_id)):
        if not getattr(unit, "building", False):
            continue
        if "Factory" not in getattr(unit, "type", ""):
            continue
        detail = _produce_type(unit, _AA_UNIT_TYPES)
        if detail is None:
            continue
        stats = unit_stats.lookup(_target_type(detail))
        if stats is not None and stats.price > 0:
            price = float(stats.price)
        else:
            price = _AA_FALLBACK_PRICE
        if (float(getattr(unit, "progress", 1.0)) >= 1.0
                and len(getattr(unit, "production_queue", ()) or ()) == 0):
            return price
        if best is None or price < best:
            best = price
    return best


def _aa_production(own, budget=None, chosen=None):
    """Queue one AA-capable mobile unit from the first idle factory.

    One, not one per factory: see ``_AA_MIN_WITH_AIR`` (1v1zq).
    """
    commands = []
    for unit in sorted(own, key=lambda item: int(item.unit_id)):
        if not getattr(unit, "building", False):
            continue
        if "Factory" not in getattr(unit, "type", ""):
            continue
        if float(getattr(unit, "progress", 1.0)) < 1.0:
            continue
        if len(getattr(unit, "production_queue", ()) or ()) != 0:
            continue
        detail = _produce_type(unit, _AA_UNIT_TYPES)
        if detail is None or not _affordable(detail, budget):
            continue
        action = _action_id(detail)
        unit_type = _target_type(detail)
        if action is None or unit_type is None:
            continue
        key = (int(unit.unit_id), unit_type)
        if chosen is not None and key in chosen:
            continue
        commands.append({
            "kind": "train",
            "factory": int(unit.unit_id),
            "unit_type": unit_type,
            "action": action,
        })
        if chosen is not None:
            chosen.add(key)
        cost = _detail_cost(detail)
        if cost is not None and budget is not None:
            budget[0] -= cost
        break
    return commands


def _mech_unit_price(own, air_threat=False, enemy_air=0):
    """Cost of the hull ``_mech_production`` would order right now, if any."""
    aa_short = bool(air_threat and _aa_unit_count(own)
                    < max(_AA_MIN_WITH_AIR, enemy_air))
    for unit in sorted(own, key=lambda item: int(item.unit_id)):
        if not getattr(unit, "building", False):
            continue
        if "mechfactory" not in str(getattr(unit, "type", "")).lower():
            continue
        if float(getattr(unit, "progress", 1.0)) < 1.0:
            continue
        if len(getattr(unit, "production_queue", ()) or ()) != 0:
            continue
        detail = None
        if aa_short:
            detail = _produce_type(unit, _AA_UNIT_TYPES)
        if detail is None:
            detail = _produce_detail(unit, "mech")
        if detail is None:
            continue
        cost = _detail_cost(detail)
        return cost if cost is not None else _MECH_HULL_FALLBACK_PRICE
    return None


def _mech_production(own, budget=None, chosen=None, air_threat=False,
                     enemy_air=0):
    """Queue one mech hull from the first idle mech factory that fits."""
    commands = []
    aa_short = bool(air_threat and _aa_unit_count(own)
                    < max(_AA_MIN_WITH_AIR, enemy_air))
    for unit in sorted(own, key=lambda item: int(item.unit_id)):
        if not getattr(unit, "building", False):
            continue
        if "mechfactory" not in str(getattr(unit, "type", "")).lower():
            continue
        if float(getattr(unit, "progress", 1.0)) < 1.0:
            continue
        if len(getattr(unit, "production_queue", ()) or ()) != 0:
            continue
        detail = None
        if aa_short:
            # mechMissile (900) is the mech factory's AA hull; mechGun cannot
            # shoot air at all.
            detail = _produce_type(unit, _AA_UNIT_TYPES)
            if detail is not None and not _affordable(detail, budget):
                detail = None
        if detail is None:
            # 用户要求：机械厂也要混编二级兵，不能永远只产列表第一项 mechGun。
            detail = _mech_mix_detail(unit, own, budget)
        if detail is None:
            continue
        action = _action_id(detail)
        unit_type = _target_type(detail)
        if action is None or unit_type is None:
            continue
        key = (int(unit.unit_id), unit_type)
        if chosen is not None and key in chosen:
            continue
        commands.append({
            "kind": "train",
            "factory": int(unit.unit_id),
            "unit_type": unit_type,
            "action": action,
        })
        if chosen is not None:
            chosen.add(key)
        cost = _detail_cost(detail)
        if cost is not None and budget is not None:
            budget[0] -= cost
        break
    return commands


# ------------------------------------------------------------------- army
def _combat_units(own):
    return [
        unit for unit in own
        if not getattr(unit, "building", False)
        and getattr(unit, "domain", "") != "build"
    ]


_FAR_BUILD_ESCORT_CELLS = 30.0


def _far_build_site(commands, own, pending_cells=None,
                    min_cells: float = _FAR_BUILD_ESCORT_CELLS):
    """Site of an outbound build whose builder has to cross open ground.

    In 1v1zo the macro kept sending the only idle builder to the 55-cell pool
    ("builders died far from base" in the runner log, three times) while the
    army held the 39-cell choke a few cells short of it.  Twenty cells are
    still inside the defended ring; 30+ is a lone walk that the AI's patrol
    picks off for a 500-credit builder.

    ``pending_cells`` are the sites already submitted and not seen yet.  They
    matter here: the plan only holds the far site for the one decision that
    submits it, and the runner reserves the cells afterwards, so without them
    the army marched to the site and back home every half second.
    """
    centre = _own_command_center(own)
    if centre is None:
        return None
    limit = min_cells * min_cells
    best = None
    points = [
        (int(command.get("x", 0)), int(command.get("y", 0)))
        for command in commands
        if command.get("kind") == "build"
    ]
    for cell in pending_cells or ():
        try:
            points.append((int(cell[0]), int(cell[1])))
        except (TypeError, IndexError, ValueError):
            continue
    for x, y in points:
        distance = ((x - centre.point.x) ** 2 + (y - centre.point.y) ** 2)
        if distance > limit and (best is None or distance > best[0]):
            best = (distance, (x, y))
    return best[1] if best else None


def _far_extractor_build(commands, own,
                         min_cells: float = _EXTRACTOR_ESCORT_CELLS):
    """Planned extractor build far enough out that the builder needs a guard."""
    centre = _own_command_center(own)
    if centre is None:
        return None
    limit = min_cells * min_cells
    for command in commands:
        if command.get("kind") != "build":
            continue
        if "extractor" not in str(command.get("building", "")).lower():
            continue
        x, y = int(command.get("x", 0)), int(command.get("y", 0))
        if (x - centre.point.x) ** 2 + (y - centre.point.y) ** 2 > limit:
            return x, y
    return None


def _forward_turret_build(commands, own, min_cells: float = 20.0):
    """Site of a planned turret build far enough out to need an escort.

    The threshold is 20 cells, not the 45-cell safe radius: the choke turret
    beside the 39-cell extractor is already a long walk through open ground
    (measured in 1v1x, the builder that far out was alone every time).
    """
    centre = _own_command_center(own)
    if centre is None:
        return None
    limit = min_cells * min_cells
    for command in commands:
        if command.get("kind") != "build":
            continue
        if "turret" not in str(command.get("building", "")).lower():
            continue
        x, y = int(command.get("x", 0)), int(command.get("y", 0))
        if (x - centre.point.x) ** 2 + (y - centre.point.y) ** 2 > limit:
            return x, y
    return None


def _escort_commands(own, target, count):
    """Send the nearest combat units with a forward builder."""
    units = [unit for unit in _combat_units(own)
             if getattr(unit, "point", None) is not None]
    units.sort(key=lambda unit: ((unit.point.x - target[0]) ** 2
                                 + (unit.point.y - target[1]) ** 2))
    ids = [int(unit.unit_id) for unit in units[:max(0, int(count))]]
    if not ids:
        return []
    return [
        {"kind": "delegate", "unit_ids": ids},
        {"kind": "move", "unit_ids": ids, "x": int(target[0]), "y": int(target[1])},
    ]


def _enemy_economy_near(point, enemies, cells: float):
    """Nearest visible enemy non-defensive building within ``cells``.

    Turrets and bunkers are skipped: this army cannot trade with a fortified
    position, it is looking for the extractor/factory that funds the AI.
    """
    limit = cells * cells
    best = None
    for unit in enemies:
        if not getattr(unit, "building", False):
            continue
        kind = str(getattr(unit, "type", "")).lower()
        if "turret" in kind or "bunker" in kind:
            continue
        p = getattr(unit, "point", None)
        if p is None:
            continue
        distance = (p.x - point[0]) ** 2 + (p.y - point[1]) ** 2
        if distance <= limit and (best is None or distance < best[0]):
            best = (distance, (int(p.x), int(p.y)))
    return best[1] if best else None


def _home_raider(own, enemies, cells: float = 22.0):
    """Nearest visible enemy ground/air unit inside our own half.

    The creep rule only reacts to enemy *buildings*; a lone raider that walks
    in unopposed is invisible to it.  Match-30: one plasmaTank (220 hp, 8.25
    cells of reach) sat 11 cells from the command centre for 76 s and killed
    the home extractor while twelve tanks held position, because every stance
    except 3 and 4 had no movement branch at all.

    ``cells`` is measured from the command centre: 22 cells covers the home
    pool, the turret line and the factories without pulling the army off a
    legitimate forward post (the contested mid pool is 30+ cells out).
    Returns a position or ``None``.
    """
    centre = _own_command_center(own)
    if centre is None:
        return None
    cp = getattr(centre, "point", None)
    if cp is None:
        return None
    limit = cells * cells
    best = None
    for enemy in enemies or ():
        if getattr(enemy, "building", False):
            continue
        if getattr(enemy, "domain", "") == "build":
            continue
        point = getattr(enemy, "point", None)
        if point is None:
            continue
        distance = (point.x - cp.x) ** 2 + (point.y - cp.y) ** 2
        if distance > limit:
            continue
        if best is None or distance < best[0]:
            best = (distance, (int(point.x), int(point.y)))
    return best[1] if best else None


def _siege_target(own, enemies):
    """Enemy mobile unit whose weapon already reaches one of our buildings.

    Match-28: two c_artillery at (71,69)/(72,68) sat 14.2 cells from the home
    extractor at (83,77) - inside their 14.5-cell reach - and shelled it from
    1000 hp to zero in 40 s while the macro head voted 0/1/2/5/6 and no
    movement branch ran.  The artillery's reach (14.5) exceeds the turret's
    (8.25) and the tank's (6.5), so it is never in range of anything except
    our buildings; it has to be walked at explicitly.

    Buildings in the enemy list are skipped and air is skipped (AA rules).
    Only units that *outrange our turret line* count (a turret reaches 8.25
    cells): a tank that walks into 6.5 cells is answered by the turrets, an
    artillery or laser tank at 9-14.5 cells is not.  Returns the nearest such
    unit's position, or ``None``.

    Only buildings within ``_SIEGE_HOME_CELLS`` of the command centre count
    (match-31 lost its army charging for a forward turret), and no charge is
    ordered while enemy air outnumbers our AA screen: walking a ground force
    into aircraft it cannot shoot is a donation.
    """
    if not enemies:
        return None
    centre = _own_command_center(own)
    if centre is None:
        return None
    home = _SIEGE_HOME_CELLS ** 2
    targets = [
        unit for unit in own
        if getattr(unit, "building", False) and getattr(unit, "point", None)
        and ((unit.point.x - centre.point.x) ** 2
             + (unit.point.y - centre.point.y) ** 2) <= home
    ]
    if not targets:
        return None
    enemy_air = _enemy_air_count(enemies)
    if enemy_air and _aa_unit_count(own) < max(1, enemy_air):
        return None
    best = None
    for enemy in enemies:
        if getattr(enemy, "building", False):
            continue
        if getattr(enemy, "domain", "") in ("build", "air"):
            continue
        reach = _unit_reach(enemy)
        if reach <= _TURRET_REACH_CELLS:
            continue
        point = getattr(enemy, "point", None)
        if point is None:
            continue
        for target in targets:
            tp = target.point
            distance = math.hypot(point.x - tp.x, point.y - tp.y)
            # One cell of margin absorbs grid rounding: at 14.2 vs 14.5 the
            # shelling has already started and a cell of drift would
            # otherwise toggle the answer off.
            if distance <= reach + 1.0:
                if best is None or distance < best[0]:
                    best = (distance, (int(point.x), int(point.y)))
                break
    return best[1] if best else None


def _extractor_raider(own, enemies, cells: float = _EXTRACTOR_DEFEND_CELLS):
    """Enemy mobile unit threatening any own extractor, wherever it stands.

    show51（match-9/10）：远矿在 30~45 格，`_home_raider` 只看指挥中心
    22 格内，远矿被两三个坦克拆掉时 12 个兵一直蹲家，收入从 3 矿掉到
    1 矿。对任何矿 16 格内的敌军都要带队去救（近战/炮兵都在这个半径内）。
    """
    limit = cells * cells
    best = None
    for _unit, pool in _structures(own, "extractor"):
        for enemy in enemies or ():
            if getattr(enemy, "building", False):
                continue
            if getattr(enemy, "domain", "") == "build":
                continue
            point = getattr(enemy, "point", None)
            if point is None:
                continue
            distance = (point.x - pool.x) ** 2 + (point.y - pool.y) ** 2
            if distance <= limit and (best is None or distance < best[0]):
                best = (distance, (int(point.x), int(point.y)))
    return best[1] if best else None


def _engage_target(post, enemies, cells: float = _DEFEND_ENGAGE_CELLS):
    """Nearest visible enemy *artillery* close to the defence post.

    Only artillery: it is the one hull that hits our buildings from outside
    every other weapon's range (290 world units vs 165 for a turret and 130
    for a tank), so the army has to walk at it.  Tanks and hover tanks close
    in on their own, and charging a visible tank while the rest of the AI's
    blob sits in the fog is how 1v1zh lost eight tanks.  Buildings are left to
    the raid rules and air to the AA rules.
    """
    limit = cells * cells
    best = None
    for unit in enemies:
        if getattr(unit, "building", False):
            continue
        if getattr(unit, "domain", "") in ("build", "air"):
            continue
        if classify_unit(str(getattr(unit, "type", ""))) != "artillery":
            continue
        point = getattr(unit, "point", None)
        if point is None:
            continue
        distance = (point.x - post[0]) ** 2 + (point.y - post[1]) ** 2
        if distance <= limit and (best is None or distance < best[0]):
            best = (distance, (int(point.x), int(point.y)))
    return best[1] if best else None


def _creep_target(enemies, own, max_cells: float = _CREEP_CELLS):
    """Nearest visible enemy building inside our territory, if any."""
    centre = _own_command_center(own)
    if centre is None:
        return None
    limit = max_cells * max_cells
    best = None
    for unit in enemies:
        if not getattr(unit, "building", False):
            continue
        point = getattr(unit, "point", None)
        if point is None:
            continue
        distance = ((point.x - centre.point.x) ** 2
                    + (point.y - centre.point.y) ** 2)
        if distance > limit:
            continue
        if best is None or distance < best[0]:
            best = (distance, (int(point.x), int(point.y)))
    return best[1] if best else None


def _rear_point(post, centre, cells: float = 4.0):
    """A point ``cells`` from ``post`` towards the own command centre."""
    if centre is None:
        return None
    point = getattr(centre, "point", None)
    if point is None:
        return None
    dx = point.x - post[0]
    dy = point.y - post[1]
    distance = math.hypot(dx, dy)
    if distance < 1.0:
        return None
    return (int(round(post[0] + dx / distance * cells)),
            int(round(post[1] + dy / distance * cells)))


# ---------------------------------------------------------------- terrain
from bridge import terrain

# 地图状态每个决策由 ``_set_map_rows`` 刷新一次；移动/拉扯只读这里，不改
# 现有调用签名。``game_s`` 拿不到时存 0，``seq`` 供没有时钟时回退。
# ``resources`` 是矿点（扫荡候选），``width/height`` 用于四象限与镜像点。
_MAP_STATE = {"rows": None, "version": 0, "game_s": 0.0, "seq": 0,
              "resources": (), "width": 0, "height": 0, "last_contact_s": -1e9,
              "own": (), "seen_units": False}
# 最近一次“目标地面不可达”的判定时刻；last_seq 是无游戏时钟时的回退。
_WATER_STATE = {"last_s": -1e9, "last_seq": -1}
_WATER_WINDOW_S = 90.0
_WATER_WINDOW_DECISIONS = 45
_WAYPOINT_LOOKAHEAD = 8
# 清剿（基地已推平、残兵未清）状态。
_CLEANUP_STATE = {"no_building_s": -1e9, "no_building_seq": -1,
                  "ever_building": False, "own_centre": None,
                  "target": None, "target_seq": -1, "sectors": {}}
# 本局见过的敌方阵容（按威胁类别、缓慢衰减）。敌方躲进迷雾后，产线仍按
# 之前学到的构成反制，而不是退回单一坦克。
_ENEMY_MEMORY = {"cats": {}, "seen_s": -1e9}
_ENEMY_MEMORY_HALF_LIFE_S = 600.0
_ENEMY_MEMORY_CAP = 60.0
_CLEANUP_AFTER_S = 20.0
_CLEANUP_AFTER_DECISIONS = 10
# 开这么久还一个敌人（哪怕是残兵）都看不到，就该主动清图扫荡。
_CLEANUP_MIN_GAME_S = 240.0
_CLEANUP_SWEEP_S = 30.0
# 扫荡点必须粘住：100x 下按 now//30 轮换等于每 0.2 秒换一次目标，
# 军团永远在路上（show64-r84 match-6 残敌 5 座建筑拖了 4000+ 游戏秒）。
_CLEANUP_SWEEP_HOLD_S = 90.0
_CLEANUP_HOME_SKIP_CELLS = 15.0
# 开视野：60 秒没有新接触就派侦察去最久没去过的区块；区块 10x10。
_SCOUT_AFTER_S = 60.0
_SCOUT_AFTER_DECISIONS = 30
_SECTOR_CELLS = 10
# 区块超过这么久没看过就算“未探索”：侦察/清剿优先去那里找剩余建筑。
_RECON_UNSEEN_AGE_S = 120.0
# 5 分钟清剿不到敌人：全图（含水/边缘）轮换，缩短步长。
_SWEEP_DESPERATE_S = 300.0


def _set_map_rows(map_data):
    """从 map_data 缓存 rows（每个决策 _plan 开头调用一次）。"""
    rows = None
    game_s = 0.0
    resources: tuple[tuple[int, int], ...] = ()
    width = height = 0
    if isinstance(map_data, Mapping):
        candidate = map_data.get("rows")
        if (isinstance(candidate, (list, tuple)) and candidate
                and all(isinstance(row, str) for row in candidate)
                and len({len(row) for row in candidate}) == 1
                and len(candidate[0]) > 0):
            rows = tuple(candidate)
            height = len(rows)
            width = len(rows[0])
        points = []
        raw_res = map_data.get("resources")
        if isinstance(raw_res, (list, tuple)):
            for item in raw_res:
                if isinstance(item, Mapping):
                    x, y = item.get("x"), item.get("y")
                elif isinstance(item, (list, tuple)) and len(item) == 2:
                    x, y = item
                else:
                    continue
                if type(x) is int and type(y) is int:
                    points.append((x, y))
        resources = tuple(points)
        raw = map_data.get("game_s")
        if isinstance(raw, (int, float)) and not isinstance(raw, bool):
            game_s = float(raw)
    if not game_s:
        # map 消息不带时钟；_plan 已把 obs.game_s 记进 _MECH_STATE。
        mech = globals().get("_MECH_STATE")
        if isinstance(mech, dict):
            last = mech.get("last_s")
            if (isinstance(last, (int, float)) and not isinstance(last, bool)
                    and last > 0.0):
                game_s = float(last)
    prev_game_s = float(_MAP_STATE.get("game_s", 0.0) or 0.0)
    match_id = ""
    if isinstance(map_data, Mapping):
        raw_mid = map_data.get("match_id")
        if isinstance(raw_mid, str) and raw_mid:
            match_id = raw_mid
    prev_match = str(_MAP_STATE.get("match_id") or "")
    new_match = (rows != _MAP_STATE["rows"]
                 or (match_id and prev_match and match_id != prev_match)
                 or (game_s > 0.0 and prev_game_s > 0.0 and game_s + 5.0 < prev_game_s)
                 # 没有 match_id 时才按时钟判定新对局；100x 下决策偶尔
                 # 卡 1 秒就是 100+ 游戏秒，旧阈值会把同一局每几秒重置一次，
                 # 清剿计时永远不成立（show64-r84 match-6 残敌 5 座推不掉）。
                 or (not match_id and game_s > prev_game_s + 120.0))
    if match_id:
        _MAP_STATE["match_id"] = match_id
    if new_match:
        _MAP_STATE["version"] = int(_MAP_STATE.get("version", 0)) + 1
        _WATER_STATE["last_s"] = -1e9
        _WATER_STATE["last_seq"] = -1
        _CLEANUP_STATE["no_building_s"] = -1e9
        _CLEANUP_STATE["no_building_seq"] = -1
        _CLEANUP_STATE["ever_building"] = False
        _CLEANUP_STATE["sectors"] = {}
        _CLEANUP_STATE["own_centre"] = None
        _CLEANUP_STATE["target"] = None
        _CLEANUP_STATE["target_s"] = -1e9
        _CLEANUP_STATE["sweep_i"] = 0
        _ENEMY_MEMORY["cats"].clear()
        _ENEMY_MEMORY["seen_s"] = -1e9
        _ENEMY_LAST["sectors"].clear()
        _ENEMY_LAST["cleared"] = []
        _MAP_STATE["last_contact_s"] = -1e9
        _MAP_STATE["seen_units"] = False
        _MAP_STATE["own"] = ()
    _MAP_STATE["rows"] = rows
    _MAP_STATE["game_s"] = game_s
    _MAP_STATE["seq"] = int(_MAP_STATE.get("seq", 0)) + 1
    _MAP_STATE["resources"] = resources
    _MAP_STATE["width"] = width
    _MAP_STATE["height"] = height


def _note_water_unreachable(game_s=None):
    """记录一次“目标地面不可达”（隔水/岛上），供计划层优先出空军。"""
    if game_s is None:
        game_s = _MAP_STATE.get("game_s", 0.0)
    try:
        _WATER_STATE["last_s"] = float(game_s)
    except (TypeError, ValueError):
        _WATER_STATE["last_s"] = 0.0
    _WATER_STATE["last_seq"] = int(_MAP_STATE.get("seq", 0))


def _water_attack_active(game_s=None) -> bool:
    """最近 90 游戏秒内出现过“目标地面不可达”的判定。

    有真实游戏时钟（>0）时按秒比较；否则按决策序号近似 90 秒窗口
    （策略约每 2 秒决策一次）。
    """
    last = float(_WATER_STATE.get("last_s", -1e9))
    if last <= -1e8:
        return False
    now = _MAP_STATE.get("game_s", 0.0) if game_s is None else game_s
    try:
        now = float(now)
    except (TypeError, ValueError):
        now = 0.0
    if now > 0.0 and last > 0.0:
        return 0.0 <= now - last <= _WATER_WINDOW_S
    last_seq = int(_WATER_STATE.get("last_seq", -1))
    return int(_MAP_STATE.get("seq", 0)) - last_seq <= _WATER_WINDOW_DECISIONS


def _note_cleanup_seen(enemies, own):
    """记录清剿状态：敌方建筑是否可见、当前可见敌人数与己方指挥中心。"""
    now = float(_MAP_STATE.get("game_s", 0.0) or 0.0)
    seq = int(_MAP_STATE.get("seq", 0))
    units = tuple(enemies or ())
    if own:
        # 自己单位也要算视野覆盖，否则己方半场永远“没看过”。
        _MAP_STATE["own"] = tuple(own)
    seen = bool(units)
    # 决策层只在敌人列表非空时才调用本函数；空列表靠上一 tick 的标记
    # 延续“最近接触”，让 60 秒/5 分钟的无接触计时能走完。
    if seen:
        _MAP_STATE["seen_units"] = True
        _MAP_STATE["last_contact_s"] = now
    elif not _MAP_STATE.get("seen_units", False):
        # 从没接触过敌人：从开局起算，而不是等首次接触。
        if float(_MAP_STATE.get("last_contact_s", -1e9)) <= -1e8:
            _MAP_STATE["last_contact_s"] = 0.0
    has_building = any(getattr(unit, "building", False) for unit in units)
    if has_building:
        _CLEANUP_STATE["ever_building"] = True
        _CLEANUP_STATE["no_building_s"] = -1e9
        _CLEANUP_STATE["no_building_seq"] = -1
    elif not units and (_CLEANUP_STATE.get("ever_building", False)
                        or now >= _CLEANUP_MIN_GAME_S):
        # 建筑曾可见、现在连残兵都看不到：也要起算“无建筑”计时，
        # 否则敌方基地被推平后清剿永远不激活。开局过了几分钟还什么都
        # 看不到也一样起算：100x 下状态可能被时钟误判重置过，不能死等
        # “见过建筑”这个标记（show64-r84 match-6 残敌 5 座推不掉）。
        if _CLEANUP_STATE.get("no_building_s", -1e9) <= -1e8:
            _CLEANUP_STATE["no_building_s"] = now
            _CLEANUP_STATE["no_building_seq"] = seq
    elif units:
        # 有可见残兵但没有敌方建筑：从这一刻起计时。
        if _CLEANUP_STATE.get("no_building_s", -1e9) <= -1e8:
            _CLEANUP_STATE["no_building_s"] = now
            _CLEANUP_STATE["no_building_seq"] = seq
    _mark_visible_sectors(_MAP_STATE.get("own", ()), units, now)
    # own 为空也要更新（_attack_target 不带 own；由 _cleanup_target 传入）。
    centre = _own_command_center(own or ())
    point = getattr(centre, "point", None) if centre is not None else None
    if point is not None:
        _CLEANUP_STATE["own_centre"] = (int(point.x), int(point.y))


def _sector_key(x, y):
    return int(x) // _SECTOR_CELLS, int(y) // _SECTOR_CELLS


def _mark_visible_sectors(own, enemies, now):
    """用己方/可见敌人坐标近似“视野覆盖”，记下每个区块最近一次被看到的时间。"""
    sectors = _CLEANUP_STATE.setdefault("sectors", {})
    stamp = now if now > 0.0 else float(_MAP_STATE.get("seq", 0))
    for unit in tuple(own or ()) + tuple(enemies or ()):
        point = getattr(unit, "point", None)
        if point is None:
            continue
        sectors[_sector_key(point.x, point.y)] = stamp


def _explore_target(own, want=None, min_age=0.0):
    """开视野：挑最久没被看到的区块中心，优先陆地，其次水面。

    返回 (target, kind)；kind 为 "land"/"water"，调用方据此决定陆军能否去。
    ``want`` 为 "land"/"water" 时只看该类区块（水上侦察/船只开图用）。
    ``min_age`` 内的区块算“刚看过”，跳过；默认 0 只排除本 tick 视野内的区块。
    """
    width = int(_MAP_STATE.get("width") or 0)
    height = int(_MAP_STATE.get("height") or 0)
    rows = _MAP_STATE.get("rows")
    if width <= 0 or height <= 0 or not rows:
        return None
    sectors = _CLEANUP_STATE.get("sectors", {})
    centre = _CLEANUP_STATE.get("own_centre")
    now = float(_MAP_STATE.get("game_s", 0.0) or 0.0)
    stamp = now if now > 0.0 else float(_MAP_STATE.get("seq", 0))
    scored = []
    cols = (width + _SECTOR_CELLS - 1) // _SECTOR_CELLS
    lines = (height + _SECTOR_CELLS - 1) // _SECTOR_CELLS
    for sy in range(lines):
        for sx in range(cols):
            cx = min(width - 1, sx * _SECTOR_CELLS + _SECTOR_CELLS // 2)
            cy = min(height - 1, sy * _SECTOR_CELLS + _SECTOR_CELLS // 2)
            if centre is not None and (
                    (cx - centre[0]) ** 2 + (cy - centre[1]) ** 2
                    <= _CLEANUP_HOME_SKIP_CELLS ** 2):
                continue
            walkable = terrain.walkable_at(rows, cx, cy)
            if not walkable:
                # 区块中心可能是水/障碍：陆地目标就近吸附，水面保留原点。
                land = terrain.nearest_walkable(rows, cx, cy, max_radius=4)
                kind = "land" if land is not None else "water"
                point = land if land is not None else (cx, cy)
            else:
                kind = "land"
                point = (cx, cy)
            last = float(sectors.get((sx, sy), -1e9))
            # 从未看过的最优先；其次最久没去；陆地略优先于水面。
            age = (stamp - last) if last > -1e8 else (stamp + 1e6)
            if min_age > 0.0 and last > -1e8 and age < min_age:
                continue
            scored.append((age, 1 if kind == "land" else 0, point, kind))
    if want is not None:
        scored = [item for item in scored if item[3] == want]
    if not scored:
        return None
    scored.sort(reverse=True)
    return scored[0][2], scored[0][3]


def _scout_units(own):
    """廉价侦察：scout / spyDrone 优先，其次任意空军。"""
    preferred: list[Any] = []
    air: list[Any] = []
    for unit in own or ():
        if getattr(unit, "building", False):
            continue
        kind = str(getattr(unit, "type", "")).lower()
        if "scout" in kind or "spydrone" in kind or "spy" in kind:
            preferred.append(unit)
        elif _domain_group(unit) == "air":
            air.append(unit)
    return preferred or air


def _explore_commands(own, enemies):
    """长时间没有新接触时，派 1-2 个侦察单位去最久没看过的区块。"""
    if enemies:
        return []
    rows = _MAP_STATE.get("rows")
    if not rows:
        return []
    now = float(_MAP_STATE.get("game_s", 0.0) or 0.0)
    last = float(_MAP_STATE.get("last_contact_s", -1e9))
    if now > 0.0:
        # 从没接触过就从开局算起，满 60 秒再派侦察。
        since = now - (last if last > 0.0 else 0.0)
        if since < _SCOUT_AFTER_S:
            return []
    elif int(_MAP_STATE.get("seq", 0)) < _SCOUT_AFTER_DECISIONS:
        return []
    scouts = _scout_units(own)
    if not scouts:
        return []
    target = _explore_target(own)
    if target is None:
        return []
    point, kind = target
    commands: list[dict[str, Any]] = []
    for unit in scouts[:2]:
        unit_id = int(unit.unit_id)
        if _domain_group(unit) == "air":
            commands.append({"kind": "delegate", "unit_ids": [unit_id]})
            commands.append({"kind": "move", "unit_ids": [unit_id],
                             "x": int(point[0]), "y": int(point[1])})
            continue
        # 地面侦察只能去陆地目标：水面区块换成最久没看的陆地。
        if kind != "land":
            land = _explore_target(own, want="land")
            if land is None:
                continue
            point = land[0]
        source = getattr(unit, "point", None)
        start = None if source is None else (int(source.x), int(source.y))
        waypoints, _, resolved = _waypoint_move_commands(
            rows, [(unit_id, start, point)])
        if resolved:
            commands.extend(waypoints)
    return commands


_RECON_STATE = {"unit_id": None}


def _unseen_sector_target(own):
    """还有没看过/很久没看的区块时返回它，否则 None。"""
    return _explore_target(own, min_age=_RECON_UNSEEN_AGE_S)


def _recon_commands(own, enemies, game_s):
    """派一个廉价侦察持续开图，敌人露头也不停；有水就派船探水面。

    用户反馈（2026-12-01）：整局只在门口和敌人纠缠，不去开拓地图视野，
    永远找不到敌方基地；而且只探陆地，海上可能有敌方基地。
    用户反馈（2026-12-02）：敌方还剩建筑躲在未探索区时，侦察见到一座建筑
    就停手，既不再开图也不去清剩下的基地。现在只有“全图都看过”才停；
    见到敌方建筑但仍有未探索区块时照常派侦察。
    """
    rows = _MAP_STATE.get("rows")
    if not rows:
        return []
    # 每个决策都刷新视野区块：否则 army != 3 的回合没人盖章，侦察会被反复
    # 派回同一个“未探索”区块。
    _mark_visible_sectors(own, enemies, float(_MAP_STATE.get("game_s", 0.0) or 0.0))
    unexplored = _unseen_sector_target(own) is not None
    if (not unexplored
            and any(getattr(unit, "building", False) for unit in enemies or ())):
        _RECON_STATE["unit_id"] = None
        return []
    mobile = [unit for unit in own or ()
              if not getattr(unit, "building", False)]
    scouts = _scout_units(own)
    air = [unit for unit in mobile if _domain_group(unit) == "air"]
    sea = [unit for unit in mobile if _domain_group(unit) == "sea"]
    commands: list[dict[str, Any]] = []
    # 水面开图：有船就派一艘去最久没看过的水面区块（海图上敌方可能在海上）。
    water_target = _explore_target(own, want="water")
    if sea and water_target is not None:
        point, _kind = water_target
        unit_id = int(sea[0].unit_id)
        commands.append({"kind": "delegate", "unit_ids": [unit_id]})
        commands.append({"kind": "move", "unit_ids": [unit_id],
                         "x": int(point[0]), "y": int(point[1])})
    if not scouts:
        return commands
    active = _RECON_STATE.get("unit_id")
    unit = None
    if active is not None:
        unit = next((item for item in scouts
                     if int(item.unit_id) == active), None)
    if unit is None:
        unit = scouts[0]
        _RECON_STATE["unit_id"] = int(unit.unit_id)
    target = _explore_target(own)
    if target is None:
        return commands
    point, kind = target
    if kind == "water" and _domain_group(unit) != "air":
        # 地面侦察去不了水面：改派空军；没有空军就选下一个陆地区块。
        if air and int(air[0].unit_id) != int(unit.unit_id):
            unit = air[0]
            _RECON_STATE["unit_id"] = int(unit.unit_id)
        else:
            target = _explore_target(own, want="land")
            if target is None:
                return commands
            point, kind = target
    unit_id = int(unit.unit_id)
    if _domain_group(unit) == "air" or kind != "land":
        commands.append({"kind": "delegate", "unit_ids": [unit_id]})
        commands.append({"kind": "move", "unit_ids": [unit_id],
                         "x": int(point[0]), "y": int(point[1])})
        return commands
    source = getattr(unit, "point", None)
    start = None if source is None else (int(source.x), int(source.y))
    waypoints, _, resolved = _waypoint_move_commands(
        rows, [(unit_id, start, point)])
    if resolved:
        commands.extend(waypoints)
    return commands


def _cleanup_active(enemies) -> bool:
    """敌方基地已被推平且残兵未清（一段时间内没有敌方建筑）。

    可见敌人列表为空也算清剿：基地推平后敌人可能全部躲进没视野的地方，
    这时应该轮换扫荡而不是回原基地集结。前提是“曾见建筑”或“无建筑
    计时器已在走”，避免开局就把空视野当成清剿。
    """
    units = tuple(enemies or ())
    if any(getattr(unit, "building", False) for unit in units):
        return False
    if not _CLEANUP_STATE.get("ever_building", False):
        if _CLEANUP_STATE.get("no_building_s", -1e9) <= -1e8:
            return False
    now = float(_MAP_STATE.get("game_s", 0.0) or 0.0)
    if now > 0.0:
        start = float(_CLEANUP_STATE.get("no_building_s", -1e9))
        if start > 0.0:
            return now - start >= _CLEANUP_AFTER_S
        # 计时器还没建立（例如本 tick 才进入）：先记下，下一 tick 起算。
        _CLEANUP_STATE["no_building_s"] = now
        _CLEANUP_STATE["no_building_seq"] = int(_MAP_STATE.get("seq", 0))
        return False
    start_seq = int(_CLEANUP_STATE.get("no_building_seq", -1))
    if start_seq < 0:
        _CLEANUP_STATE["no_building_seq"] = int(_MAP_STATE.get("seq", 0))
        return False
    return int(_MAP_STATE.get("seq", 0)) - start_seq >= _CLEANUP_AFTER_DECISIONS


# 用户反馈（2026-12-02）：二维前线后，基地周围常同时出现 2~3 股敌人。
# 军团不能三路同时开打。打哪一路不写死：每路抽一组特征，线性权重从实战
# 结果在线学习（消灭/损失血量做奖励），权重存 rl/runs/front_policy.json。
_FRONT_STATE = {"units": (), "target": None, "regions": None,
                "region_version": -1}
_FRONT_CLUSTER_CELLS = 18.0
# 一次“选路”的评估窗口：到点按这一路掉了多少血、自己掉了多少血更新权重。
_FRONT_HORIZON_S = 90.0
_FRONT_HORIZON_DECISIONS = 45
_FRONT_LR = 0.03
_FRONT_FEATURES = 8
_FRONT_LEARN = {"weights": None, "baseline": 0.0, "updates": 0,
                "pending": None, "dbg_s": -1e9}


def _enemy_fronts(enemies, cluster_cells=_FRONT_CLUSTER_CELLS):
    """把可见敌人按空间聚类成“路”（同一股跨扇区也不拆开）。"""
    units = [unit for unit in enemies or ()
             if getattr(unit, "point", None) is not None]
    if not units:
        return []
    size = max(4.0, float(cluster_cells))
    limit = size * size
    buckets: dict[tuple[int, int], list[int]] = {}
    points = [(float(unit.point.x), float(unit.point.y)) for unit in units]
    for i, (x, y) in enumerate(points):
        buckets.setdefault((int(x // size), int(y // size)), []).append(i)
    parent = list(range(len(units)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for (bx, by), group in buckets.items():
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                other = buckets.get((bx + dx, by + dy))
                if not other:
                    continue
                for i in group:
                    xi, yi = points[i]
                    for j in other:
                        if j <= i:
                            continue
                        xj, yj = points[j]
                        if (xi - xj) ** 2 + (yi - yj) ** 2 <= limit:
                            ri, rj = find(i), find(j)
                            if ri != rj:
                                parent[rj] = ri
    fronts: dict[int, list[Any]] = {}
    for i, unit in enumerate(units):
        fronts.setdefault(find(i), []).append(unit)
    return list(fronts.values())


def _land_regions(rows, width, height):
    """可走区域标签（每张地图算一次），判断某一路陆军到不到得了。"""
    version = int(_MAP_STATE.get("version", 0))
    if (_FRONT_STATE.get("regions") is not None
            and _FRONT_STATE.get("region_version") == version):
        return _FRONT_STATE["regions"]
    from collections import deque

    walk = terrain.WALKABLE
    labels = [[-1] * width for _ in range(height)]
    region = 0
    for sy in range(height):
        row = rows[sy]
        for sx in range(width):
            if labels[sy][sx] >= 0 or row[sx] not in walk:
                continue
            labels[sy][sx] = region
            queue = deque([(sx, sy)])
            while queue:
                x, y = queue.popleft()
                for dx, dy in _DIRS8:
                    nx, ny = x + dx, y + dy
                    if not (0 <= nx < width and 0 <= ny < height):
                        continue
                    if labels[ny][nx] >= 0 or rows[ny][nx] not in walk:
                        continue
                    if dx and dy and (rows[y][nx] not in walk
                                      and rows[ny][x] not in walk):
                        continue
                    labels[ny][nx] = region
                    queue.append((nx, ny))
            region += 1
    _FRONT_STATE["regions"] = labels
    _FRONT_STATE["region_version"] = version
    return labels


def _front_land_reachable(centre, units, rows, width, height):
    """这一路是否与己方基地在同一块可走陆地上。"""
    if centre is None or not rows or width <= 0 or height <= 0:
        return True
    labels = _land_regions(rows, width, height)

    def label_at(x, y):
        x, y = int(x), int(y)
        if not (0 <= x < width and 0 <= y < height):
            return -1
        if labels[y][x] >= 0:
            return labels[y][x]
        snapped = terrain.nearest_walkable(rows, x, y, max_radius=6)
        if snapped is None:
            return -1
        return labels[snapped[1]][snapped[0]]

    base = label_at(centre.point.x, centre.point.y)
    if base < 0:
        return True
    cx = sum(float(unit.point.x) for unit in units) / len(units)
    cy = sum(float(unit.point.y) for unit in units) / len(units)
    return label_at(cx, cy) == base


def _front_centre(units):
    return (sum(float(unit.point.x) for unit in units) / len(units),
            sum(float(unit.point.y) for unit in units) / len(units))


def _front_features(centre, units, own, rows, width, height):
    """一路敌人的可观察特征（全部 0~1，权重由在线学习决定大小和符号）。"""
    own_mobile = [unit for unit in own or ()
                  if not getattr(unit, "building", False)]
    own_hp = sum(float(getattr(unit, "hp", 0) or 0) for unit in own_mobile)
    cx, cy = _front_centre(units)
    combat = [unit for unit in units if not getattr(unit, "building", False)]
    buildings = [unit for unit in units if getattr(unit, "building", False)]
    enemy_hp = sum(float(getattr(unit, "hp", 0) or 0) for unit in units)
    air = sum(1 for unit in combat if _unit_is_air(unit))
    diag = max(1.0, math.hypot(width, height))
    distance = diag
    if centre is not None:
        distance = math.hypot(cx - centre.point.x, cy - centre.point.y)
    near = 0
    if own_mobile:
        near = sum(
            1 for unit in own_mobile
            if getattr(unit, "point", None) is not None
            and (float(unit.point.x) - cx) ** 2
            + (float(unit.point.y) - cy) ** 2 <= 20.0 ** 2)
    turrets = sum(1 for unit in buildings
                  if "turret" in str(getattr(unit, "type", "") or "").lower())
    reachable = _front_land_reachable(centre, units, rows, width, height)
    return (
        1.0 if reachable else 0.0,
        min(1.0, len(combat) / max(1.0, len(own_mobile) + 1.0)),
        min(1.0, len(buildings) / 3.0),
        min(1.0, distance / diag),
        min(1.0, enemy_hp / max(1.0, own_hp + 1.0)),
        min(1.0, air / max(1.0, len(combat))),
        min(1.0, near / max(1.0, len(own_mobile))),
        1.0 if distance <= 24.0 else 0.0,
    )


def _front_policy_path():
    import os

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    return os.path.join(root, "rl", "runs", "front_policy.json")


def _front_weights():
    if _FRONT_LEARN["weights"] is not None:
        return _FRONT_LEARN["weights"]
    import json

    weights = [0.0] * _FRONT_FEATURES
    try:
        with open(_front_policy_path(), "r", encoding="utf-8") as handle:
            data = json.load(handle)
        raw = data.get("weights")
        if isinstance(raw, list) and len(raw) == _FRONT_FEATURES:
            weights = [float(value) for value in raw]
        _FRONT_LEARN["baseline"] = float(data.get("baseline", 0.0))
        _FRONT_LEARN["updates"] = int(data.get("updates", 0))
    except (OSError, ValueError, TypeError):
        pass
    _FRONT_LEARN["weights"] = weights
    return weights


def _front_save():
    import json

    try:
        with open(_front_policy_path(), "w", encoding="utf-8") as handle:
            json.dump({
                "features": ["reachable", "combat_ratio", "buildings",
                             "distance", "enemy_hp_ratio", "air_ratio",
                             "own_near_ratio", "near_base"],
                "weights": [round(value, 5) for value in _front_weights()],
                "baseline": round(float(_FRONT_LEARN["baseline"]), 5),
                "updates": int(_FRONT_LEARN["updates"]),
            }, handle, ensure_ascii=False)
    except OSError:
        pass


def _front_pick(feature_rows):
    """按学到的权重抽一路；更新次数少时保留探索。"""
    import random

    weights = _front_weights()
    scores = [sum(w * f for w, f in zip(weights, row)) for row in feature_rows]
    updates = int(_FRONT_LEARN["updates"])
    explore = max(0.05, 0.5 / (1.0 + updates / 8.0))
    if random.random() < explore:
        return random.randrange(len(feature_rows))
    return max(range(len(scores)), key=lambda i: scores[i])


def _front_hp_map(units):
    return {int(unit.unit_id): float(getattr(unit, "hp", 0) or 0)
            for unit in units or () if getattr(unit, "unit_id", None) is not None}


def _front_window_done(pending, now, seq):
    if now > 0.0:
        return now - pending["start_s"] >= _FRONT_HORIZON_S
    return seq - pending["start_seq"] >= _FRONT_HORIZON_DECISIONS


def _front_finish(own, enemies, now):
    """窗口结束：按这一路敌方掉血和己方损失更新权重。"""
    pending = _FRONT_LEARN.get("pending")
    if pending is None:
        return
    _FRONT_LEARN["pending"] = None
    enemy_now = _front_hp_map(enemies)
    own_now = _front_hp_map([unit for unit in own or ()
                             if not getattr(unit, "building", False)])
    # 视野里消失按“被打掉/被打退”计（推进时这一路基本都在视野内）。
    enemy_lost = sum(max(0.0, hp - enemy_now.get(unit_id, 0.0))
                     for unit_id, hp in pending["enemy_hp"].items())
    own_lost = sum(max(0.0, hp - own_now.get(unit_id, 0.0))
                   for unit_id, hp in pending["own_hp"].items())
    build_now = _front_hp_map([unit for unit in own or ()
                               if getattr(unit, "building", False)])
    build_lost = sum(max(0.0, hp - build_now.get(unit_id, 0.0))
                     for unit_id, hp in pending.get("building_hp", {}).items())
    # 用“这一路被打掉的比例 − 我方损失比例”，避免后期大军血量让奖励趋近 0。
    # 基地/建筑掉血也计入负奖励，防止学成“专挑远处软柿子、家里被拆”。
    enemy_frac = min(1.0, enemy_lost / max(1.0, pending["enemy_total"]))
    own_frac = min(1.0, own_lost / max(1.0, pending["own_total"]))
    build_frac = min(1.0, build_lost / max(1.0, pending.get("building_total", 0.0)))
    reward = max(-1.0, min(1.0, enemy_frac - own_frac - build_frac))
    baseline = float(_FRONT_LEARN["baseline"])
    advantage = reward - baseline
    _FRONT_LEARN["baseline"] = baseline * 0.95 + reward * 0.05
    weights = _front_weights()
    for i, value in enumerate(pending["features"]):
        weights[i] += _FRONT_LR * advantage * value
    _FRONT_LEARN["updates"] = int(_FRONT_LEARN["updates"]) + 1
    _front_save()
    if now - float(_FRONT_LEARN["dbg_s"]) >= 500.0:
        _FRONT_LEARN["dbg_s"] = now
        print(f"front-learn t={now:.0f} updates={_FRONT_LEARN['updates']} "
              f"reward={reward:+.3f} weights="
              f"[{', '.join(f'{w:+.2f}' for w in weights)}]", flush=True)


def _front_match(fronts, centre):
    best = None
    for units in fronts:
        cx, cy = _front_centre(units)
        distance = (cx - centre[0]) ** 2 + (cy - centre[1]) ** 2
        if distance <= _FRONT_CLUSTER_CELLS ** 2 and (
                best is None or distance < best[0]):
            best = (distance, units)
    return best[1] if best else None


# 区域安全记忆（用户问题 2026-12-03：清掉一路后凭什么判断那边安全）：
# 每个 16 格扇区记最后一次看到敌人的游戏秒；45 秒内见过敌人的扇区算“热”，
# 只有真正有军队在附近才让建造者过去。被打散的那一路记成“已清区”，
# 在有效期内优先去那边铺矿（吃对方留下的经济点）。
_ENEMY_LAST = {"sectors": {}, "cleared": []}
_ENEMY_LAST_CELLS = 16
_RECENT_ENEMY_S = 45.0
_CLEARED_HOLD_S = 240.0
_CLEARED_RADIUS_CELLS = 28.0


def _note_enemy_seen(enemies, now):
    if now <= 0.0:
        return
    sectors = _ENEMY_LAST["sectors"]
    for unit in enemies or ():
        point = getattr(unit, "point", None)
        if point is None:
            continue
        sectors[(int(point.x) // _ENEMY_LAST_CELLS,
                 int(point.y) // _ENEMY_LAST_CELLS)] = float(now)
    if len(sectors) > 4096:
        cutoff = now - _RECENT_ENEMY_S
        _ENEMY_LAST["sectors"] = {
            key: stamp for key, stamp in sectors.items() if stamp >= cutoff}


def _enemy_recent_near(x, y, now):
    """这个格子附近 45 游戏秒内是否见过敌人（含相邻扇区）。"""
    if now <= 0.0:
        return False
    sectors = _ENEMY_LAST["sectors"]
    if not sectors:
        return False
    sx = int(x) // _ENEMY_LAST_CELLS
    sy = int(y) // _ENEMY_LAST_CELLS
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            stamp = sectors.get((sx + dx, sy + dy))
            if stamp is not None and now - stamp <= _RECENT_ENEMY_S:
                return True
    return False


def _note_cleared_side(centre, now):
    if now <= 0.0 or centre is None:
        return
    cleared = [item for item in _ENEMY_LAST["cleared"]
               if now - item[2] <= _CLEARED_HOLD_S]
    cleared.append((float(centre[0]), float(centre[1]), float(now)))
    _ENEMY_LAST["cleared"] = cleared[-8:]


def _cleared_side_bonus(x, y, now):
    if now <= 0.0:
        return 0
    limit = _CLEARED_RADIUS_CELLS ** 2
    for cx, cy, stamp in _ENEMY_LAST["cleared"]:
        if now - stamp <= _CLEARED_HOLD_S and (
                (x - cx) ** 2 + (y - cy) ** 2 <= limit):
            return 1
    return 0


def _learned_front(own, enemies):
    """多路敌人时选一路推进；只有一路时返回 None（沿用整体目标逻辑）。

    选择不是固定规则：每路特征过线性权重，权重用实战掉血/损失在线更新。
    """
    centre = _own_command_center(own)
    rows = _MAP_STATE.get("rows")
    width = int(_MAP_STATE.get("width") or 0)
    height = int(_MAP_STATE.get("height") or 0)
    now = float(_MAP_STATE.get("game_s", 0.0) or 0.0)
    seq = int(_MAP_STATE.get("seq", 0))
    _note_enemy_seen(enemies, now)
    fronts = _enemy_fronts(enemies)
    pending = _FRONT_LEARN.get("pending")
    if pending is not None:
        if _front_window_done(pending, now, seq):
            _front_finish(own, enemies, now)
        else:
            held = _front_match(fronts, pending["centre"])
            if held is not None:
                _FRONT_STATE["target"] = pending["centre"]
                return held
            # 这一路在视野里散掉了：记成已清区，之后优先去那边扩矿。
            _note_cleared_side(pending["centre"], now)
            _front_finish(own, enemies, now)
    if len(fronts) < 2:
        _FRONT_STATE["target"] = None
        return None
    feature_rows = [
        _front_features(centre, units, own, rows, width, height)
        for units in fronts
    ]
    index = _front_pick(feature_rows)
    units = fronts[index]
    _FRONT_STATE["target"] = _front_centre(units)
    _FRONT_LEARN["pending"] = {
        "features": feature_rows[index],
        "centre": _FRONT_STATE["target"],
        "enemy_hp": _front_hp_map(units),
        "own_hp": _front_hp_map([unit for unit in own or ()
                                 if not getattr(unit, "building", False)]),
        "building_hp": _front_hp_map([unit for unit in own or ()
                                      if getattr(unit, "building", False)]),
        "enemy_total": sum(float(getattr(unit, "hp", 0) or 0)
                           for unit in units),
        "own_total": sum(float(getattr(unit, "hp", 0) or 0)
                         for unit in own or ()
                         if not getattr(unit, "building", False)),
        "building_total": sum(float(getattr(unit, "hp", 0) or 0)
                              for unit in own or ()
                              if getattr(unit, "building", False)),
        "start_s": now,
        "start_seq": seq,
    }
    if now - float(_FRONT_LEARN["dbg_s"]) >= 500.0:
        _FRONT_LEARN["dbg_s"] = now
        print(f"front-pick t={now:.0f} fronts={len(fronts)} pick={index} "
              f"features=[{', '.join(f'{v:.2f}' for v in feature_rows[index])}] "
              f"updates={_FRONT_LEARN['updates']}", flush=True)
    return units


def _enemy_centroid(enemies):
    points = [(int(unit.point.x), int(unit.point.y)) for unit in enemies or ()
              if getattr(unit, "point", None) is not None]
    if not points:
        return None
    x = sum(p[0] for p in points) / len(points)
    y = sum(p[1] for p in points) / len(points)
    return _round_half_up(x), _round_half_up(y)


def _cleanup_sweep_target(enemies, own):
    """清剿时没有可见敌人：先扫还没看过的区块，其次按时间轮换扫荡点。

    用户反馈（2026-12-02）：敌方剩余建筑常躲在未探索区，旧逻辑只会按
    30 秒轮换象限/角落，部队在已知区域兜圈子永远找不到。现在只要还有
    超过 ``_RECON_UNSEEN_AGE_S`` 没看过的区块，就直接去那里；全图都看过
    才退回轮换（矿点 + 四象限 + 基地镜像 + 水面/边缘）。
    """
    centre = _CLEANUP_STATE.get("own_centre")
    if centre is None:
        _centre_unit = _own_command_center(own or ())
        point = getattr(_centre_unit, "point", None) if _centre_unit else None
        if point is not None:
            centre = (int(point.x), int(point.y))
    now = float(_MAP_STATE.get("game_s", 0.0) or 0.0)
    sticky = _CLEANUP_STATE.get("target")
    sticky_at = float(_CLEANUP_STATE.get("target_s", -1e9))
    if (sticky is not None and now > 0.0
            and 0.0 <= now - sticky_at < _CLEANUP_SWEEP_HOLD_S):
        return tuple(sticky)
    # 未探索区块优先：陆军去陆地，空军/侦察去水面。找到就把部队派过去，
    # 找到建筑后 _attack_target 会接管。
    unseen = (_explore_target(own, want="land", min_age=_RECON_UNSEEN_AGE_S)
              or _explore_target(own, min_age=_RECON_UNSEEN_AGE_S))
    if unseen is not None:
        point, _kind = unseen
        target = (int(point[0]), int(point[1]))
        _CLEANUP_STATE["target"] = target
        _CLEANUP_STATE["target_s"] = now
        _CLEANUP_STATE["target_seq"] = int(_MAP_STATE.get("seq", 0))
        return target
    width = int(_MAP_STATE.get("width") or 0)
    height = int(_MAP_STATE.get("height") or 0)
    rows = _MAP_STATE.get("rows")
    last_contact = float(_MAP_STATE.get("last_contact_s", -1e9))
    desperate = bool(now > 0.0 and last_contact > 0.0
                     and now - last_contact >= _SWEEP_DESPERATE_S)
    candidates: list[tuple[int, int]] = []
    if desperate and width > 0 and height > 0:
        cols = (width + _SECTOR_CELLS - 1) // _SECTOR_CELLS
        lines = (height + _SECTOR_CELLS - 1) // _SECTOR_CELLS
        for sy in range(lines):
            for sx in range(cols):
                cx = min(width - 1, sx * _SECTOR_CELLS + _SECTOR_CELLS // 2)
                cy = min(height - 1, sy * _SECTOR_CELLS + _SECTOR_CELLS // 2)
                candidates.append((cx, cy))
    if width > 0 and height > 0:
        for qx, qy in ((0.25, 0.25), (0.75, 0.25), (0.25, 0.75), (0.75, 0.75)):
            candidates.append((int(width * qx), int(height * qy)))
        if centre is not None:
            candidates.append((int(width - 1 - centre[0]),
                               int(height - 1 - centre[1])))
        # 水面/边缘角落也纳入候选：空军/侦察直飞才能看到海上敌军。
        for qx, qy in ((0.05, 0.05), (0.95, 0.05), (0.05, 0.95), (0.95, 0.95)):
            candidates.append((min(width - 1, int(width * qx)),
                               min(height - 1, int(height * qy))))
        if rows:
            # 找几个水面格作为候选中心。
            water_cells = []
            for y in range(0, height, max(1, height // 12)):
                row = rows[y] if y < len(rows) else ""
                for x in range(0, width, max(1, width // 12)):
                    if x < len(row) and row[x] not in terrain.WALKABLE:
                        water_cells.append((x, y))
            candidates.extend(water_cells[:12])
    candidates.extend((int(x), int(y))
                      for x, y in _MAP_STATE.get("resources", ()))
    if centre is not None:
        limit = _CLEANUP_HOME_SKIP_CELLS ** 2
        candidates = [
            point for point in candidates
            if (point[0] - centre[0]) ** 2 + (point[1] - centre[1]) ** 2 > limit]
    if not candidates:
        return None
    # 每次换目标前进一格，保证所有候选都会走到；旧公式按 now//step
    # 取样会因步长与列表长度不互素而只覆盖一半（show64-r84 match-8
    # 角落残敌 9 座建筑一直轮不到）。
    index = int(_CLEANUP_STATE.get("sweep_i", 0)) % len(candidates)
    _CLEANUP_STATE["sweep_i"] = index + 1
    target = candidates[index]
    _CLEANUP_STATE["target"] = target
    _CLEANUP_STATE["target_s"] = now
    _CLEANUP_STATE["target_seq"] = int(_MAP_STATE.get("seq", 0))
    return target


def _cleanup_target(enemies, own):
    """清剿模式的目标：可见敌人中点；没有可见敌人则轮换扫荡点。

    返回 (target, kind)：kind 为 "enemy"（可见敌人）、"sweep"（扫荡点，
    可能是水面）；None 表示不在清剿。
    """
    # 每个决策刷新一次：建筑是否可见、最近接触时间、视野区块、己方中心。
    _note_cleanup_seen(enemies, own)
    if not _cleanup_active(enemies):
        return None
    centroid = _enemy_centroid(_FRONT_STATE.get("units") or enemies)
    if centroid is not None:
        return centroid, "enemy"
    sweep = _cleanup_sweep_target(enemies, own)
    if sweep is None:
        return None
    return sweep, "sweep"


# 碾压优势下编制票也让军团推进；门槛取在正常攒波（26）之上。
_OVERWHELM_MIN_ARMY = 40
_OVERWHELM_MARGIN = 10
# 军团规模超过这个数就不逐单位发航点，交给引擎自己寻路。
_MASS_ARMY_DIRECT = 200


def _overwhelming_push(own, enemies, army, defence_ready) -> bool:
    """编制票（0/1/2/5/6）不移动军团；碾压优势时不能再干等。"""
    if army == 3:
        return False
    ours = len(_combat_units(own))
    theirs = len(_combat_units(enemies))
    if not defence_ready:
        # 基地塔被拆光后 defence_ready 永远为假，1000 个兵 vs 3 个可见
        # 敌人也会死守（r89 match-36 卡在 t=38900 无法结束对局）。
        # 绝对碾压时防线不再是前提。
        return ours >= 200 and ours >= 5 * theirs + 40
    if army == 4:
        # 防守票但残敌已不成气候（show64-r84 match-9：697 个兵守家，
        # 对方只剩 24 个兵 9 座建筑）。军团不能整局蹲家，去清图。
        return ours >= 80 and theirs * 10 <= ours
    return ours >= _OVERWHELM_MIN_ARMY and ours >= 2 * theirs + _OVERWHELM_MARGIN


def _domain_group(unit) -> str:
    """air / sea / ground；land、unknown 都按地面处理（保守绕水）。"""
    domain = str(getattr(unit, "domain", "") or "").lower()
    if domain == "air":
        return "air"
    if domain in ("sea", "navy"):
        return "sea"
    return "ground"


def _unit_is_air(unit) -> bool:
    if _domain_group(unit) == "air":
        return True
    return unit_stats.is_air(getattr(unit, "type", ""),
                             getattr(unit, "movement", None))


def _can_attack_air_unit(unit) -> bool:
    kind = getattr(unit, "type", "")
    stats = unit_stats.lookup(kind)
    if stats is not None:
        return bool(stats.can_attack_air)
    return unit_stats.can_attack_air(kind)


_DIRS8 = (
    (-1, -1), (0, -1), (1, -1),
    (-1, 0), (1, 0),
    (-1, 1), (0, 1), (1, 1),
)
# 目标 -> 全图到目标的 BFS 步数场。以前每个单位单独跑一次 BFS，100 个单位
# 的推进/拉扯一帧要 1~3 真实秒；100x 下这段时间就是几百游戏秒的空转。
_WAYPOINT_FIELD_CACHE: dict[tuple, dict] = {}


def _distance_field(rows, dest):
    """从 dest 反向 BFS 得到每个可行走格到 dest 的步数（8 邻接）。"""
    rows_t = tuple(rows)
    gx, gy = int(dest[0]), int(dest[1])
    key = (rows_t, gx, gy)
    cached = _WAYPOINT_FIELD_CACHE.get(key)
    if cached is not None:
        return cached
    walk = terrain.WALKABLE
    height = len(rows_t)
    width = len(rows_t[0]) if height else 0
    if not (0 <= gx < width and 0 <= gy < height):
        return None
    if rows_t[gy][gx] not in walk:
        snapped = terrain.nearest_walkable(rows_t, gx, gy, max_radius=6)
        if snapped is None:
            return None
        gx, gy = snapped
    from collections import deque
    field = {(gx, gy): 0}
    queue = deque([(gx, gy)])
    while queue:
        cx, cy = queue.popleft()
        step = field[(cx, cy)] + 1
        for dx, dy in _DIRS8:
            nx, ny = cx + dx, cy + dy
            if nx < 0 or nx >= width or ny < 0 or ny >= height:
                continue
            if rows_t[ny][nx] not in walk:
                continue
            if dx and dy and (rows_t[cy][nx] not in walk
                              and rows_t[ny][cx] not in walk):
                continue
            if (nx, ny) in field:
                continue
            field[(nx, ny)] = step
            queue.append((nx, ny))
    if len(_WAYPOINT_FIELD_CACHE) >= 8:
        _WAYPOINT_FIELD_CACHE.clear()
    _WAYPOINT_FIELD_CACHE[key] = field
    return field


def _field_waypoint(rows, field, start, lookahead=_WAYPOINT_LOOKAHEAD):
    """从 start 沿步数场贪心下坡，走 lookahead 步作为 move 航点。"""
    if field is None:
        return None
    rows_t = tuple(rows)
    x, y = int(start[0]), int(start[1])
    cur = field.get((x, y))
    if cur is None:
        snapped = terrain.nearest_walkable(rows_t, x, y, max_radius=6)
        if snapped is None:
            return None
        x, y = snapped
        cur = field.get((x, y))
        if cur is None:
            return None
    walk = terrain.WALKABLE
    for _ in range(max(0, int(lookahead))):
        if cur <= 0:
            break
        best = None
        for dx, dy in _DIRS8:
            nx, ny = x + dx, y + dy
            value = field.get((nx, ny))
            if value is None or value >= cur:
                continue
            if dx and dy and (rows_t[y][nx] not in walk
                              and rows_t[ny][x] not in walk):
                continue
            if best is None or value < best[0]:
                best = (value, nx, ny)
        if best is None:
            break
        cur, x, y = best
    return (x, y)


def _waypoint_move_commands(rows, pairs):
    """按地面航点分组发 delegate+move；航点为 None 的单位跳过（原地）。

    ``pairs`` 是 ``(unit_id, start, dest)``。返回
    ``(commands, 尝试数, 已找到航点的单位数)``。
    """
    groups: dict[tuple[int, int], list[int]] = {}
    attempted = 0
    fields: dict[tuple[int, int], dict] = {}
    for unit_id, start, dest in pairs:
        if start is None or dest is None:
            continue
        attempted += 1
        dest_key = (int(dest[0]), int(dest[1]))
        field = fields.get(dest_key)
        if field is None:
            field = _distance_field(rows, dest_key)
            fields[dest_key] = field
        waypoint = _field_waypoint(rows, field, start)
        if waypoint is None:
            continue
        key = (int(waypoint[0]), int(waypoint[1]))
        groups.setdefault(key, []).append(int(unit_id))
    commands: list[dict[str, Any]] = []
    for point in sorted(groups):
        ids = sorted(groups[point])
        if not ids:
            continue
        commands.append({"kind": "delegate", "unit_ids": list(ids)})
        commands.append({"kind": "move", "unit_ids": list(ids),
                         "x": point[0], "y": point[1]})
    return commands, attempted, sum(len(ids) for ids in groups.values())


def _legacy_move_commands(mobile, target, artillery_to):
    """没有地图 rows 时的旧行为：全员一个目标。"""
    if artillery_to is None:
        ids = sorted({int(unit.unit_id) for unit in mobile})
        if not ids:
            return []
        return [
            {"kind": "delegate", "unit_ids": list(ids)},
            {"kind": "move", "unit_ids": list(ids),
             "x": int(target[0]), "y": int(target[1])},
        ]
    artillery: list[int] = []
    others: list[int] = []
    for unit in mobile:
        if _classify_unit(getattr(unit, "type", "")) == "artillery":
            artillery.append(int(unit.unit_id))
        else:
            others.append(int(unit.unit_id))
    commands: list[dict[str, Any]] = []
    for ids, point in ((sorted(others), target),
                       (sorted(artillery), artillery_to)):
        if not ids:
            continue
        commands.append({"kind": "delegate", "unit_ids": list(ids)})
        commands.append({"kind": "move", "unit_ids": list(ids),
                         "x": int(point[0]), "y": int(point[1])})
    return commands


_SHORE_RANGE_CELLS = 14.0


def _is_water_enemy(enemy, rows) -> bool:
    """水面敌军：domain 为 sea/navy/water，或坐标落在不可行走格上。

    飞在水面上空的空军不算水面敌军：它们要按空军处理。
    """
    if _unit_is_air(enemy):
        return False
    domain = str(getattr(enemy, "domain", "") or "").lower()
    if domain in ("sea", "navy", "water", "ship"):
        return True
    point = getattr(enemy, "point", None)
    if point is None or not rows:
        return False
    return _is_water_point(rows, (int(point.x), int(point.y)))


def _is_water_point(rows, point) -> bool:
    """坐标落在不可行走格（水/障碍）上。"""
    if point is None or not rows:
        return False
    x, y = int(point[0]), int(point[1])
    if y < 0 or y >= len(rows) or x < 0 or x >= len(rows[y]):
        return False
    return not terrain.walkable_at(rows, x, y)


def _shore_point(rows, start, target, reach):
    """陆军去水边最近可走格：远程单位贴近到射程内，其余在岸边待机。

    只在离水面目标最近的几个可走格里做寻路，避免每次决策对 29x29
    区域逐格 BFS。
    """
    if start is None or target is None:
        return None
    tx, ty = int(target[0]), int(target[1])
    radius = max(2, int(round(reach)) if reach > 0.0 else 4)
    candidates = []
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            cx, cy = tx + dx, ty + dy
            if terrain.walkable_at(rows, cx, cy):
                candidates.append((dx * dx + dy * dy, cy, cx))
    candidates.sort()
    sx, sy = int(start[0]), int(start[1])
    for _, cy, cx in candidates[:2]:
        waypoint = terrain.next_waypoint(rows, (sx, sy), (cx, cy),
                                         lookahead=_WAYPOINT_LOOKAHEAD)
        if waypoint is not None:
            return waypoint
    return None


_WATER_NEAR_RADIUS = 8


def _water_point_near(rows, target, radius=_WATER_NEAR_RADIUS):
    """目标附近最近的真实水面格（"~"），给海军当靠岸航点。"""
    if target is None or not rows:
        return None
    tx, ty = int(target[0]), int(target[1])
    best = None
    for dy in range(-radius, radius + 1):
        cy = ty + dy
        if cy < 0 or cy >= len(rows):
            continue
        row = rows[cy]
        for dx in range(-radius, radius + 1):
            cx = tx + dx
            if cx < 0 or cx >= len(row) or row[cx] != "~":
                continue
            key = (dx * dx + dy * dy, cy, cx)
            if best is None or key < best[0]:
                best = (key, cx, cy)
    return (best[1], best[2]) if best else None


def _target_on_water(rows, target) -> bool:
    """目标点是否真的在水里：落在不可走格且最近可走格在 2 格以外。

    陆军/陆军的质心偶尔会压到河/桥上，那种情况仍按普通地面目标处理。
    """
    if not _is_water_point(rows, target):
        return False
    near = terrain.nearest_walkable(rows, int(target[0]), int(target[1]),
                                    max_radius=2)
    return near is None


def _water_enemy_commands(rows, own, enemies):
    """可见水面敌军：空军直攻；陆军只走到岸边（远程贴近射程），不下水。

    ``enemies`` 可以是真实单位，也可以是 ``(x, y)`` 坐标（水面扫荡点）。
    """
    water = [enemy for enemy in enemies or ()
             if _is_water_enemy(enemy, rows)
             or (isinstance(enemy, (tuple, list))
                 and _is_water_point(rows, enemy))]
    if not water:
        return []
    points = [(int(enemy[0]), int(enemy[1]))
              if isinstance(enemy, (tuple, list))
              else (int(enemy.point.x), int(enemy.point.y))
              for enemy in water]
    commands: list[dict[str, Any]] = []
    air_ids: list[int] = []
    shore_pairs = []
    for unit in own or ():
        if getattr(unit, "building", False):
            continue
        if _domain_group(unit) in ("air", "sea"):
            # 自家空军/海军直接去水面目标；海军本来就在水里。
            air_ids.append(int(unit.unit_id))
            continue
        if _domain_group(unit) != "ground":
            continue
        point = getattr(unit, "point", None)
        start = None if point is None else (int(point.x), int(point.y))
        if start is None:
            continue
        nearest = min(points, key=lambda p: (
            (p[0] - start[0]) ** 2 + (p[1] - start[1]) ** 2))
        reach = _unit_reach(unit)
        # 远程单位已在射程内就原地开火，不必再往岸边挤。
        if reach > 0.0 and math.hypot(
                nearest[0] - start[0], nearest[1] - start[1]) <= reach:
            continue
        shore = _shore_point(rows, start, nearest,
                             reach if reach >= _SHORE_RANGE_CELLS else 3.0)
        if shore is not None:
            shore_pairs.append((int(unit.unit_id), start, shore))
    if air_ids:
        ids = sorted(set(air_ids))
        target = points[0]
        commands.append({"kind": "delegate", "unit_ids": list(ids)})
        commands.append({"kind": "move", "unit_ids": list(ids),
                         "x": int(target[0]), "y": int(target[1])})
    if shore_pairs:
        shore_commands, _, _ = _waypoint_move_commands(rows, shore_pairs)
        commands.extend(shore_commands)
    return commands


# 用户反馈（2026-12-01）：原地抽搐——每 0.5 秒重算并重发几乎相同的走位，
# 单位在两点间来回抖。计划层记住每个单位上次下达的目标：目标变化不大、
# 且单位已经在目标附近时不再重发；已经站在目标上也直接跳过。
_MOVE_MEMORY: dict[int, tuple[float, int, int]] = {}
_MOVE_STATE = {"last_s": -1e9}
_MOVE_STICKY_S = 5.0
_MOVE_STICKY_CELLS = 3.0
_MOVE_NEAR_CELLS = 6.0
_MOVE_ARRIVE_CELLS = 1.5


def _command_unit_ids(command):
    try:
        return tuple(int(uid) for uid in command.get("unit_ids") or ())
    except (TypeError, ValueError):
        return ()


def _stabilize_move_orders(commands, own, game_s):
    """抑制原地抽搐：短时间内目标几乎没变的 move 不再重发。"""
    global _MOVE_MEMORY
    try:
        last_s = float(_MOVE_STATE.get("last_s", -1e9))
    except (TypeError, ValueError):
        last_s = -1e9
    if game_s + 5.0 < last_s:
        _MOVE_MEMORY = {}
    _MOVE_STATE["last_s"] = game_s
    positions = {}
    for unit in own or ():
        point = getattr(unit, "point", None)
        if point is not None:
            positions[int(unit.unit_id)] = (float(point.x), float(point.y))
    out: list[Any] = []
    index = 0
    total = len(commands)
    while index < total:
        head = commands[index]
        if not isinstance(head, dict):
            out.append(head)
            index += 1
            continue
        delegate = None
        if (head.get("kind") == "delegate" and index + 1 < total
                and isinstance(commands[index + 1], dict)
                and commands[index + 1].get("kind") == "move"
                and _command_unit_ids(head)
                == _command_unit_ids(commands[index + 1])):
            delegate = head
            move = commands[index + 1]
            index += 2
        elif head.get("kind") == "move":
            move = head
            index += 1
        else:
            out.append(head)
            index += 1
            continue
        try:
            mx, my = int(move["x"]), int(move["y"])
        except (KeyError, TypeError, ValueError):
            if delegate is not None:
                out.append(delegate)
            out.append(move)
            continue
        kept = []
        for uid in _command_unit_ids(move):
            here = positions.get(uid)
            if here is not None and max(abs(here[0] - mx),
                                        abs(here[1] - my)) <= _MOVE_ARRIVE_CELLS:
                continue
            previous = _MOVE_MEMORY.get(uid)
            if (previous is not None and here is not None
                    and 0.0 <= game_s - previous[0] < _MOVE_STICKY_S
                    and max(abs(mx - previous[1]),
                            abs(my - previous[2])) <= _MOVE_STICKY_CELLS
                    and max(abs(here[0] - mx),
                            abs(here[1] - my)) <= _MOVE_NEAR_CELLS):
                continue
            kept.append(uid)
            _MOVE_MEMORY[uid] = (game_s, mx, my)
        if not kept:
            continue
        if delegate is not None:
            out.append(dict(delegate, unit_ids=kept))
        out.append(dict(move, unit_ids=kept))
    if len(_MOVE_MEMORY) > 4096:
        _MOVE_MEMORY = {uid: memo for uid, memo in _MOVE_MEMORY.items()
                        if game_s - memo[0] < 120.0}
    return out


_OVERSEAS_AIR_WAVE = 20
_OVERSEAS_DEBUG = {"s": -1e9}
_HOVER_TYPES = frozenset({"heavyhovertank", "hovertank", "hovercraft"})
# 引擎硬上限 1000 个机动单位；留 100 个槽位给空军/海军。
_MOBILE_SOFT_CAP = 900
_MOBILE_WATER_GROUND_CAP = 700
_CAP_DEBUG = {"s": -1e9}


def _overseas_commands(mobile, target):
    """隔水敌情：陆军留着，空军攒够一波再出动，海军开到目标外海。

    单机或两条船零散送上去只会被孤岛上的防空/炮塔逐个吃掉（实测）。
    空军每帧全量重发没有意义，所以不到阈值就原地攒兵。
    """
    air = [unit for unit in mobile if _domain_group(unit) == "air"]
    sea = [unit for unit in mobile if _domain_group(unit) == "sea"]
    # 悬浮单位能过水，是孤岛清剿的地面主力，别和普通陆军一起按住。
    hover = [unit for unit in mobile
             if str(getattr(unit, "type", "")).lower() in _HOVER_TYPES]
    now = float(_MAP_STATE.get("game_s", 0.0) or 0.0)
    if now - float(_OVERSEAS_DEBUG.get("s", -1e9)) >= 500.0:
        _OVERSEAS_DEBUG["s"] = now
        print(f"overseas t={now:.0f} air={len(air)} sea={len(sea)} "
              f"hover={len(hover)} wave={_OVERSEAS_AIR_WAVE}", flush=True)
    commands: list[dict[str, Any]] = []
    if len(air) >= _OVERSEAS_AIR_WAVE:
        ids = sorted({int(unit.unit_id) for unit in air})
        commands.append({"kind": "delegate", "unit_ids": list(ids)})
        commands.append({"kind": "move", "unit_ids": list(ids),
                         "x": int(target[0]), "y": int(target[1])})
    if hover:
        ids = sorted({int(unit.unit_id) for unit in hover})
        commands.append({"kind": "delegate", "unit_ids": list(ids)})
        commands.append({"kind": "move", "unit_ids": list(ids),
                         "x": int(target[0]), "y": int(target[1])})
    if sea:
        rows = _MAP_STATE.get("rows")
        wp = _water_point_near(rows, target) if rows is not None else None
        if wp is not None:
            ids = sorted({int(unit.unit_id) for unit in sea})
            commands.append({"kind": "delegate", "unit_ids": list(ids)})
            commands.append({"kind": "move", "unit_ids": list(ids),
                             "x": int(wp[0]), "y": int(wp[1])})
    return commands


# 运输船/运输机把工人送到隔水资源的岛上抢矿。状态跨帧保留，
# 一局只跑一条运输线；任何一步失败都回到 idle 重新挑。
_FERRY: dict[str, Any] = {"phase": "idle"}
_FERRY_TRANSPORT_TYPES = frozenset({
    "hovercraft", "landingcraft", "dropship", "experimentaldropship",
    "experimentalcarrier",
})


def _ferry_commands(own, map_data, game_s, busy_builder_ids=None,
                    enemies=(), credits=None) -> list[dict[str, Any]]:
    """ferry one builder to an island resource point, unload, build there."""
    world = _read_map(map_data)
    centre = _own_command_center(own)
    state = _FERRY
    if world is None or centre is None:
        state.update(phase="idle")
        return []
    if game_s + 5.0 < float(state.get("t") or 0.0):
        state.update(phase="idle")
    width, height, rows, resources = world
    occupied = _occupied_cells(own, enemies)
    base = (int(centre.point.x), int(centre.point.y))
    island = None
    for x, y in resources:
        if not (0 <= x < width and 0 <= y < height):
            continue
        if (x, y) in occupied:
            continue
        if terrain.ground_reachable(rows, base, (x, y)):
            continue
        island = (int(x), int(y))
        break
    if island is None:
        state.update(phase="idle")
        return []
    phase = str(state.get("phase") or "idle")
    if phase == "wait":
        # 矿已经下单但还没出现在快照里：等建筑落地，别把工人又送一次。
        claimed = tuple(state.get("cell") or ())
        if claimed and claimed in occupied:
            state.update(phase="idle")
        elif game_s - float(state.get("t") or 0.0) > 90.0:
            state.update(phase="idle")
        return []
    by_id = {int(unit.unit_id): unit for unit in own}
    transports = [
        unit for unit in own
        if not getattr(unit, "building", False)
        and str(getattr(unit, "type", "") or "").lower()
        in _FERRY_TRANSPORT_TYPES
    ]
    busy = {int(unit_id) for unit_id in (busy_builder_ids or ())}
    builders = [
        unit for unit in own
        if not getattr(unit, "building", False)
        and str(getattr(unit, "domain", "") or "").lower() == "build"
        and int(unit.unit_id) not in busy
    ]
    if not transports:
        state.update(phase="idle")
        return []

    if game_s - float(_FERRY.get("_dbg_s") or -1e9) >= 500.0:
        _FERRY["_dbg_s"] = game_s
        print(f"ferry t={game_s:.0f} island={island} phase={state.get('phase')} "
              f"transports={len(transports)} builders={len(builders)}", flush=True)

    transport = by_id.get(state.get("transport"))
    builder = by_id.get(state.get("builder"))
    if phase != "idle" and (transport is None or state.get("cell") != island):
        state.update(phase="idle")
        phase = "idle"
    if phase == "idle":
        if not builders:
            return []
        builder = min(builders, key=lambda unit: int(unit.unit_id))
        transport = min(
            transports,
            key=lambda unit: (int(unit.point.x) - builder.point.x) ** 2
            + (int(unit.point.y) - builder.point.y) ** 2)
        state.update(phase="board", transport=int(transport.unit_id),
                     builder=int(builder.unit_id), cell=island, t=game_s)
        phase = "board"
    started = float(state.get("t") or 0.0)
    elapsed = game_s - started
    tid = int(state["transport"])
    bid = int(state["builder"])

    if phase == "board":
        if builder is None:
            state.update(phase="sail", t=game_s)
            return _ferry_sail(transport, island)
        action = str(getattr(builder, "action", "idle") or "idle")
        if action == "e":
            if elapsed > 120.0:
                # 登船指令一直挂着（船满/被挡）会把 2 个建造者锁死整局。
                state.update(phase="idle")
            return []
        if builder.point is not None and transport is not None:
            dx = builder.point.x - transport.point.x
            dy = builder.point.y - transport.point.y
            far = dx * dx + dy * dy > 64
        else:
            far = False
        if far:
            return [{"kind": "delegate", "unit_ids": [tid]},
                    {"kind": "move", "unit_ids": [tid],
                     "x": int(builder.point.x), "y": int(builder.point.y)}]
        if elapsed > 30.0:
            state.update(phase="idle")
            return []
        return [{"kind": "board", "unit_ids": [bid], "target_unit_id": tid}]

    if phase == "sail":
        if transport is None:
            state.update(phase="idle")
            return []
        distance = ((int(transport.point.x) - island[0]) ** 2
                    + (int(transport.point.y) - island[1]) ** 2)
        if distance <= 9:
            state.update(phase="drop", t=game_s)
            phase = "drop"
        else:
            return _ferry_sail(transport, island)

    if phase == "drop":
        if builder is not None and builder.point is not None:
            near = ((int(builder.point.x) - island[0]) ** 2
                    + (int(builder.point.y) - island[1]) ** 2) <= 36
            if near:
                state.update(phase="claim", t=game_s)
                phase = "claim"
            elif elapsed > 40.0:
                state.update(phase="idle")
                return []
        if phase == "drop":
            return [{"kind": "act", "unit_ids": [tid], "action": "109"}]

    if phase == "claim":
        if builder is None or builder.point is None:
            state.update(phase="idle")
            return []
        for detail in _details(builder):
            if not _available(detail) or not detail.get("building"):
                continue
            target = _target_type(detail)
            if target is None or "extractor" not in str(target).lower():
                continue
            footprint = _footprint(detail)
            action = _action_id(detail)
            if footprint is None or action is None:
                continue
            price = _detail_cost(detail)
            if credits is not None and price is not None and credits < price:
                return []
            state.update(phase="wait", t=game_s)
            return [{
                "kind": "build",
                "builder_ids": [bid],
                "building": target,
                "x": int(island[0]),
                "y": int(island[1]),
                "action": action,
                "footprint": dict(footprint),
            }]
        if elapsed > 60.0:
            state.update(phase="idle")
    return []


def _ferry_sail(transport, island):
    if transport is None or transport.point is None:
        return []
    return [{"kind": "delegate", "unit_ids": [int(transport.unit_id)]},
            {"kind": "move", "unit_ids": [int(transport.unit_id)],
             "x": int(island[0]), "y": int(island[1])}]


def _movement_commands(own, target, artillery_to=None, game_s=None,
                       enemies=None, avoid_air=False):
    mobile = [
        unit for unit in own
        if not getattr(unit, "building", False)
        and getattr(unit, "domain", "") != "build"
    ]
    if not mobile or target is None:
        return []
    rows = _MAP_STATE.get("rows")
    if rows is None:
        return _legacy_move_commands(mobile, target, artillery_to)

    # 目标落在水里（海上敌军/水面扫荡点）：陆军只走到岸边，空军直飞。
    if _target_on_water(rows, target):
        water_commands = _water_enemy_commands(rows, mobile, (tuple(target),))
        if water_commands:
            return water_commands

    # 目标在隔水的岛上（陆军不可达）：陆军原地待命，空军攒一波再压上，
    # 海军去目标附近的海面。show64-r85 match-10：残敌 9 座建筑缩在
    # 右上角孤岛，1000 个兵每帧被派到岸边堆着谁也打不到。
    centre = _own_command_center(own)
    point = getattr(centre, "point", None) if centre is not None else None
    if (point is not None
            and not terrain.ground_reachable(
                rows, (int(point.x), int(point.y)),
                (int(target[0]), int(target[1])))):
        # 记下“隔水目标”：产线据此把槽位让给空军。
        _note_water_unreachable(game_s)
        return _overseas_commands(mobile, target)

    if len(mobile) >= _MASS_ARMY_DIRECT:
        # 满编军团逐单位发航点会把游戏压到 1fps（实测 1000 单位、1300 条
        # 命令/帧，游戏时间几乎不走）。直接给引擎一个目标让它自己寻路。
        ground_air = [unit for unit in mobile if _domain_group(unit) != "sea"]
        sea_units = [unit for unit in mobile if _domain_group(unit) == "sea"]
        commands: list[dict[str, Any]] = []
        if ground_air:
            ids = sorted({int(unit.unit_id) for unit in ground_air})
            commands.append({"kind": "delegate", "unit_ids": list(ids)})
            commands.append({"kind": "move", "unit_ids": list(ids),
                             "x": int(target[0]), "y": int(target[1])})
        if sea_units:
            ids = sorted({int(unit.unit_id) for unit in sea_units})
            commands.append({"kind": "delegate", "unit_ids": list(ids)})
            commands.append({"kind": "move", "unit_ids": list(ids),
                             "x": int(target[0]), "y": int(target[1])})
        return commands

    commands: list[dict[str, Any]] = []
    ground: list[Any] = []
    air_direct: list[int] = []
    sea_units: list[Any] = []
    for unit in mobile:
        group = _domain_group(unit)
        if group == "ground":
            ground.append(unit)
        elif group == "sea":
            sea_units.append(unit)
        else:
            air_direct.append(int(unit.unit_id))
    if air_direct:
        ids = sorted(set(air_direct))
        commands.append({"kind": "delegate", "unit_ids": list(ids)})
        commands.append({"kind": "move", "unit_ids": list(ids),
                         "x": int(target[0]), "y": int(target[1])})
    if sea_units:
        # 海军不能上岸：目标在水里就直扑；在陆地上就开到目标附近的水面
        # （比如敌方沿海基地的外海），找不到水面就留在原地守自家海域。
        sea_target = (tuple(target) if _is_water_point(rows, target)
                      else _water_point_near(rows, target))
        if sea_target is not None:
            ids = sorted({int(unit.unit_id) for unit in sea_units})
            commands.append({"kind": "delegate", "unit_ids": list(ids)})
            commands.append({"kind": "move", "unit_ids": list(ids),
                             "x": int(sea_target[0]),
                             "y": int(sea_target[1])})

    target_pairs = []
    artillery_pairs = []
    air_threats = _air_all_threats(enemies) if avoid_air else ()
    for unit in ground:
        point = getattr(unit, "point", None)
        start = None if point is None else (int(point.x), int(point.y))
        unit_id = int(unit.unit_id)
        if (artillery_to is not None
                and _classify_unit(getattr(unit, "type", "")) == "artillery"):
            dest = artillery_to
            threats = _air_threats_for(unit, air_threats)
            if threats:
                dest = _air_avoid_goal(unit, dest, threats)
            artillery_pairs.append((unit_id, start, dest))
        else:
            dest = target
            threats = _air_threats_for(unit, air_threats)
            if threats:
                dest = _air_avoid_goal(unit, dest, threats)
            target_pairs.append((unit_id, start, dest))
    waypoint_commands, attempted, resolved = _waypoint_move_commands(
        rows, target_pairs)
    commands.extend(waypoint_commands)
    if artillery_pairs:
        artillery_commands, _, _ = _waypoint_move_commands(rows, artillery_pairs)
        commands.extend(artillery_commands)
    if attempted and resolved == 0:
        # 所有地面单位都到不了目标：陆军不过水，空军照打。
        _note_water_unreachable(game_s)
    return commands


_KITE_MARGIN_CELLS = 1.5
_KITE_STANDOFF_CELLS = 2.0


# 修复湾一次只修一个单位（用户 2026-12-03 指出）。每个湾记住当前病人，
# 修满才换下一个；不要把一群残血单位同时塞过去。
_REPAIR_HP_FRACTION = 0.65
_REPAIR_DONE_FRACTION = 0.98
_REPAIR_PATIENT_CELLS = 40.0
_REPAIR_ENEMY_CELLS = 12.0
_REPAIR_STATE: dict[str, Any] = {"match": None, "patient": {}}


def _repair_bays(own):
    return [unit for unit in own
            if getattr(unit, "building", False)
            and "repairbay" in str(getattr(unit, "type", "")).lower()
            and getattr(unit, "point", None) is not None
            and float(getattr(unit, "progress", 1.0) or 0.0) >= 1.0]


def _repair_candidates(own, enemies, bay):
    out = []
    for unit in own:
        if getattr(unit, "building", False):
            continue
        if getattr(unit, "domain", "") == "build":
            continue
        point = getattr(unit, "point", None)
        max_hp = float(getattr(unit, "max_hp", 0) or 0)
        if point is None or max_hp <= 0.0:
            continue
        fraction = float(getattr(unit, "hp", 0) or 0) / max_hp
        if fraction > _REPAIR_HP_FRACTION:
            continue
        if _enemy_near(unit, enemies, _REPAIR_ENEMY_CELLS):
            continue
        if (math.hypot(point.x - bay.point.x, point.y - bay.point.y)
                > _REPAIR_PATIENT_CELLS):
            continue
        out.append((fraction, int(unit.unit_id), unit))
    return out


def _repair_commands(own, enemies, game_s, match_id=None):
    """Route one damaged unit per repair bay home to heal (one at a time)."""
    bays = _repair_bays(own)
    if match_id != _REPAIR_STATE.get("match"):
        _REPAIR_STATE.update(match=match_id, patient={})
    if not bays:
        return []
    patients = _REPAIR_STATE.setdefault("patient", {})
    by_id = {int(unit.unit_id): unit for unit in own}
    rows = _MAP_STATE.get("rows")
    commands: list[dict[str, Any]] = []
    for bay in bays:
        bay_id = int(bay.unit_id)
        patient = by_id.get(patients.get(bay_id))
        if patient is not None:
            max_hp = float(getattr(patient, "max_hp", 0) or 0)
            fraction = float(getattr(patient, "hp", 0) or 0) / max(max_hp, 1.0)
            if (getattr(patient, "building", False)
                    or fraction >= _REPAIR_DONE_FRACTION):
                patient = None
        if patient is None:
            candidates = _repair_candidates(own, enemies, bay)
            if not candidates:
                patients.pop(bay_id, None)
                continue
            candidates.sort(key=lambda item: (item[0], item[1]))
            patient = candidates[0][2]
            patients[bay_id] = int(patient.unit_id)
        point = getattr(patient, "point", None)
        if point is None:
            continue
        unit_id = int(patient.unit_id)
        dest = (int(bay.point.x), int(bay.point.y))
        if rows is not None:
            pairs = [(unit_id, (int(point.x), int(point.y)), dest)]
            move_commands, _attempted, resolved = _waypoint_move_commands(
                rows, pairs)
            if resolved:
                commands.extend(move_commands)
            continue
        commands.append({"kind": "delegate", "unit_ids": [unit_id]})
        commands.append({"kind": "move", "unit_ids": [unit_id],
                         "x": dest[0], "y": dest[1]})
    return commands


def _strip_move_units(commands, unit_ids):
    """Remove ``unit_ids`` from earlier group moves (repair takes priority)."""
    drop = {int(uid) for uid in unit_ids}
    out = []
    for command in commands:
        if command.get("kind") in ("move", "delegate"):
            ids = [int(uid) for uid in command.get("unit_ids", ())
                   if int(uid) not in drop]
            if not ids:
                continue
            out.append(dict(command, unit_ids=ids))
        else:
            out.append(command)
    return out


def _can_answer(unit, enemy) -> bool:
    """True when ``unit`` can damage ``enemy`` at all (so a kite trades).

    A tank cannot shoot aircraft; backing away from one is flight, not kiting,
    and it splits the army for free (user report 2026-12-01).
    """
    stats = unit_stats.lookup(getattr(unit, "type", ""))
    if unit_stats.is_air(getattr(enemy, "type", ""),
                         getattr(enemy, "movement", None)):
        return bool(stats is not None and stats.can_attack_air)
    return _unit_reach(unit) > 0.0


def _can_hurt(enemy, unit) -> bool:
    """True when ``enemy`` can actually damage ``unit`` (a real threat).

    Interceptors and spy drones cannot attack ground, so a tank does not have
    to run from them (they only threaten our own aircraft).
    """
    stats = unit_stats.lookup(getattr(enemy, "type", ""))
    if unit_stats.is_air(getattr(unit, "type", ""),
                         getattr(unit, "movement", None)):
        return bool(stats is not None and stats.can_attack_air)
    if _unit_is_air(enemy):
        return unit_stats.can_attack_land(getattr(enemy, "type", ""))
    return _unit_reach(enemy) > 0.0


_AIR_AVOID_MARGIN = 1.5   # cells beyond an aircraft's weapon reach
_AIR_AVOID_SCAN = 26.0    # only aircraft this close are worth reacting to


def _air_all_threats(enemies):
    """(x, y, reach_cells) of visible aircraft that can damage ground units."""
    out = []
    for enemy in enemies or ():
        if getattr(enemy, "building", False) or not _unit_is_air(enemy):
            continue
        if not unit_stats.can_attack_land(getattr(enemy, "type", "")):
            continue
        point = getattr(enemy, "point", None)
        reach = _unit_reach(enemy)
        if point is not None and reach > 0.0:
            out.append((float(point.x), float(point.y), reach))
    return out


def _air_threats_for(unit, threats):
    """Threat bubbles that matter for one unit (only if it cannot shoot air)."""
    if not threats or _domain_group(unit) == "air":
        return []
    if _can_attack_air_unit(unit):
        return []
    point = getattr(unit, "point", None)
    if point is None:
        return []
    x, y = float(point.x), float(point.y)
    out = []
    for cx, cy, reach in threats:
        limit = reach + _AIR_AVOID_SCAN
        if (cx - x) ** 2 + (cy - y) ** 2 <= limit * limit:
            out.append((cx, cy, reach))
    return out


def _air_escape(start, threats):
    """Nearest point just outside the deepest covering aircraft reach."""
    sx, sy = float(start[0]), float(start[1])
    best = None
    for cx, cy, reach in threats:
        radius = reach + _AIR_AVOID_MARGIN
        distance = math.hypot(sx - cx, sy - cy)
        if distance > radius:
            continue
        if best is None or radius - distance > best[0]:
            ux = (sx - cx) / max(distance, 1e-6)
            uy = (sy - cy) / max(distance, 1e-6)
            best = (radius - distance,
                    (cx + ux * (radius + 1.0), cy + uy * (radius + 1.0)))
    return best[1] if best is not None else None


def _air_detour(start, goal, threats):
    """Waypoint that skirts aircraft weapon bubbles on the route to ``goal``.

    Returns None when the straight route stays outside every bubble.  A unit
    already inside a bubble steps radially out of it; a target inside a bubble
    is approached only up to the bubble edge.
    """
    sx, sy = float(start[0]), float(start[1])
    gx, gy = float(goal[0]), float(goal[1])
    dx, dy = gx - sx, gy - sy
    span = math.hypot(dx, dy)
    best = None
    for cx, cy, reach in threats:
        radius = reach + _AIR_AVOID_MARGIN
        if span <= 1e-6:
            t = 0.0
        else:
            t = ((cx - sx) * dx + (cy - sy) * dy) / (span * span)
            t = max(0.0, min(1.0, t))
        px, py = sx + t * dx, sy + t * dy
        incursion = radius - math.hypot(cx - px, cy - py)
        if incursion <= 0.0:
            continue
        start_d = math.hypot(sx - cx, sy - cy)
        goal_d = math.hypot(gx - cx, gy - cy)
        if goal_d <= radius:
            ux, uy = (gx - cx) / max(goal_d, 1e-6), (gy - cy) / max(goal_d, 1e-6)
            point = (cx + ux * (radius + 1.0), cy + uy * (radius + 1.0))
        elif start_d <= radius:
            ux, uy = (sx - cx) / max(start_d, 1e-6), (sy - cy) / max(start_d, 1e-6)
            point = (cx + ux * (radius + 1.0), cy + uy * (radius + 1.0))
        elif span <= 1e-6:
            continue
        else:
            nx, ny = -dy / span, dx / span
            one = (cx + nx * (radius + 1.0), cy + ny * (radius + 1.0))
            two = (cx - nx * (radius + 1.0), cy - ny * (radius + 1.0))
            point = (one if math.hypot(one[0] - gx, one[1] - gy)
                     <= math.hypot(two[0] - gx, two[1] - gy) else two)
        if best is None or incursion > best[0]:
            best = (incursion, point)
    if best is None:
        return None
    return (int(round(best[1][0])), int(round(best[1][1])))


def _air_avoid_goal(unit, goal, threats):
    """``goal`` replaced by a bubble-skirting waypoint when needed."""
    point = getattr(unit, "point", None)
    if point is None:
        return goal
    detour = _air_detour((int(point.x), int(point.y)), goal, threats)
    return goal if detour is None else detour


def _air_only_push_commands(mobile, target, air_threats=()):
    """敌人只剩空军：自家空军与能打空中的地面单位压上，其余原地。

    坦克追飞机只会白给；但敌机压到头上时要退出它的射程，不能站着挨打。
    地面防空单位仍按地面航点走，隔水/岛上到不了就不出发。
    """
    rows = _MAP_STATE.get("rows")
    commands: list[dict[str, Any]] = []
    air_ids: list[int] = []
    aa_ground: list[Any] = []
    escapes: list[tuple[Any, tuple[int, int]]] = []
    for unit in mobile:
        if _domain_group(unit) == "air":
            air_ids.append(int(unit.unit_id))
        elif _can_attack_air_unit(unit):
            aa_ground.append(unit)
        else:
            point = getattr(unit, "point", None)
            if point is None:
                continue
            threats = _air_threats_for(unit, air_threats)
            escape = _air_escape((int(point.x), int(point.y)), threats)
            if escape is not None:
                escapes.append((unit, escape))
    if air_ids:
        ids = sorted(set(air_ids))
        commands.append({"kind": "delegate", "unit_ids": list(ids)})
        commands.append({"kind": "move", "unit_ids": list(ids),
                         "x": int(target[0]), "y": int(target[1])})
    if aa_ground:
        if rows is None:
            ids = sorted({int(unit.unit_id) for unit in aa_ground})
            commands.append({"kind": "delegate", "unit_ids": list(ids)})
            commands.append({"kind": "move", "unit_ids": list(ids),
                             "x": int(target[0]), "y": int(target[1])})
        else:
            pairs = []
            for unit in aa_ground:
                point = getattr(unit, "point", None)
                start = None if point is None else (int(point.x), int(point.y))
                pairs.append((int(unit.unit_id), start, target))
            waypoint_commands, attempted, resolved = _waypoint_move_commands(
                rows, pairs)
            commands.extend(waypoint_commands)
            if attempted and resolved == 0:
                _note_water_unreachable()
    for unit, (x, y) in escapes:
        if rows is not None and _domain_group(unit) == "ground":
            if not terrain.walkable_at(rows, int(x), int(y)):
                snapped = terrain.nearest_walkable(rows, int(x), int(y),
                                                   max_radius=4)
                if snapped is None:
                    continue
                x, y = snapped
        commands.append({"kind": "delegate", "unit_ids": [int(unit.unit_id)]})
        commands.append({"kind": "move", "unit_ids": [int(unit.unit_id)],
                         "x": int(x), "y": int(y)})
    return commands


def _kite_commands(own, enemies, target):
    """Advance on ``target`` while only *meaningfully* kiting longer-reach foes.

    用户反馈（2026-12-01）：旧逻辑只要对方射程更长就后退，实际效果像怯战——
    还没接战就逃跑，坦克躲打不到的飞机，对着炮兵永远退在射程外再也打不到。
    现在的判定：
      * 只对“自己打得到、且对方打得到自己”的单位拉扯；
      * 只有我方射程严格大于对方、且退到对方射程外仍在我方射程内时才后退；
      * 被压制（对方射程更长或持平）时照常推进，由突击/集火解决。
      * 用户反馈（2026-12-03）：没有对空能力的单位遇到能打地面的飞机要绕开
        其射程，不能直挺挺走进去挨打（拦截机打不了地面，不用躲）。
      * 地面 push 按地形航点走；目标隔水/不可达时陆军原地，空军照打。
    """
    mobile = [
        unit for unit in own
        if not getattr(unit, "building", False)
        and getattr(unit, "domain", "") != "build"
    ]
    if not mobile:
        return []
    # 长时间没有敌人接触：派 1-2 个侦察去最久没看过的区块开视野；
    # 侦察单位不再参加下面的整队推进，避免同一单位收到两条走位指令。
    explore: list[dict[str, Any]] = []
    if not enemies:
        explore = _explore_commands(own, enemies)
        if explore:
            scouted = {int(unit_id) for command in explore
                       if command.get("kind") == "move"
                       for unit_id in command.get("unit_ids", ())}
            mobile = [unit for unit in mobile
                      if int(unit.unit_id) not in scouted]
            own = [unit for unit in own
                   if int(unit.unit_id) not in scouted]
    if target is None or not mobile:
        return explore
    rows = _MAP_STATE.get("rows")
    # 海上敌军（或目标落在水面）：空军直攻，陆军只到岸边，远程岸上开火。
    if rows is not None:
        sea = [enemy for enemy in enemies or () if _is_water_enemy(enemy, rows)]
        if sea or _target_on_water(rows, target):
            sea_commands = _water_enemy_commands(
                rows, mobile, sea or (tuple(target),))
            # 水面之外还有地面敌人时，岸上的陆军交给下面的推进逻辑；
            # 只有海军/水面目标本身才整队返回，避免陆军原地不动。
            if sea_commands and (sea or not enemies):
                return sea_commands + explore
    # 只剩空军敌人时，能打空的压上，其余地面不追（追飞机白给）。
    if enemies and all(_unit_is_air(enemy) for enemy in enemies):
        return _air_only_push_commands(
            mobile, target, _air_all_threats(enemies)) + explore
    threats = []
    for enemy in enemies:
        if getattr(enemy, "building", False):
            continue
        reach = _unit_reach(enemy)
        point = getattr(enemy, "point", None)
        if reach > 0.0 and point is not None:
            threats.append((enemy, float(point.x), float(point.y), reach))
    if not threats:
        return _movement_commands(own, target, enemies=enemies,
                                  avoid_air=True) + explore

    rows = _MAP_STATE.get("rows")
    air_threats = _air_all_threats(enemies)
    push_ground: list[tuple[Any, tuple[int, int]]] = []
    push_direct: list[int] = []
    retreats: list[tuple[Any, float, float]] = []
    for unit in mobile:
        point = getattr(unit, "point", None)
        if point is None:
            push_direct.append(int(unit.unit_id))
            continue
        x, y = float(point.x), float(point.y)
        our_reach = _unit_reach(unit)
        # 打不到飞机的地面单位绕开敌机的射程；已经身处射程内的先退到圈外。
        dest = target
        unit_air = _air_threats_for(unit, air_threats)
        if unit_air:
            dest = _air_avoid_goal(unit, target, unit_air)
            if _domain_group(unit) == "ground":
                push_ground.append((unit, dest))
            else:
                push_direct.append(int(unit.unit_id))
            continue
        worst = None
        if our_reach > 0.0:
            for enemy, ex, ey, reach in threats:
                # 打不到 / 打不到我 / 不比我射程短：都不是拉扯对象。
                if not _can_answer(unit, enemy) or not _can_hurt(enemy, unit):
                    continue
                if our_reach <= reach + _KITE_STANDOFF_CELLS:
                    continue
                distance = ((x - ex) ** 2 + (y - ey) ** 2) ** 0.5
                if distance > our_reach + _KITE_MARGIN_CELLS:
                    continue
                if worst is None or reach > worst[2]:
                    worst = (ex, ey, reach)
        if worst is None:
            if _domain_group(unit) == "ground":
                push_ground.append((unit, target))
            else:
                push_direct.append(int(unit.unit_id))
            continue
        ex, ey, reach = worst
        distance = max(1e-6, ((x - ex) ** 2 + (y - ey) ** 2) ** 0.5)
        standoff = reach + _KITE_STANDOFF_CELLS
        nx = ex + (x - ex) / distance * standoff
        ny = ey + (y - ey) / distance * standoff
        retreats.append((unit, int(round(nx)), int(round(ny))))

    commands: list[dict[str, Any]] = []
    if rows is None:
        # 旧行为：所有 push 单位一个目标。
        ids = sorted(set(push_direct)
                     | {int(unit.unit_id) for unit, _ in push_ground})
        if ids:
            commands.append({"kind": "delegate", "unit_ids": list(ids)})
            commands.append({"kind": "move", "unit_ids": list(ids),
                             "x": int(target[0]), "y": int(target[1])})
    else:
        # 空军/海军直接压向目标，不受地面可达性影响。
        if push_direct:
            ids = sorted(set(push_direct))
            commands.append({"kind": "delegate", "unit_ids": list(ids)})
            commands.append({"kind": "move", "unit_ids": list(ids),
                             "x": int(target[0]), "y": int(target[1])})
        pairs = []
        for unit, dest in push_ground:
            point = getattr(unit, "point", None)
            start = None if point is None else (int(point.x), int(point.y))
            pairs.append((int(unit.unit_id), start, dest))
        waypoint_commands, attempted, resolved = _waypoint_move_commands(
            rows, pairs)
        commands.extend(waypoint_commands)
        if attempted and resolved == 0:
            # 目标地面不可达：陆军不过水，原地待命。
            _note_water_unreachable()

    for unit, x, y in retreats:
        if rows is not None and _domain_group(unit) == "ground":
            point = getattr(unit, "point", None)
            if point is None:
                continue
            # 撤退点就在单位身边，直接下发；每单位一次 BFS 太贵（100 个单位
            # 一帧上秒），只有落点不可走时才就近吸附。
            if not terrain.walkable_at(rows, int(x), int(y)):
                snapped = terrain.nearest_walkable(rows, int(x), int(y),
                                                   max_radius=4)
                if snapped is None:
                    continue
                x, y = snapped
        commands.append({"kind": "delegate", "unit_ids": [int(unit.unit_id)]})
        commands.append({"kind": "move", "unit_ids": [int(unit.unit_id)],
                         "x": int(x), "y": int(y)})
    return commands + explore


def _unit_reach(unit) -> float:
    """Weapon reach of one unit in map cells (0 for unarmed)."""
    from rl.unit_stats import attack_range, reach_cells

    kind = getattr(unit, "type", "") or ""
    domain = str(getattr(unit, "domain", "") or "")
    movement = "BUILD" if getattr(unit, "building", False) else domain.upper()
    return reach_cells(attack_range(kind, movement))


def _attack_target(enemies, hint=None):
    focus = _FRONT_STATE.get("units") or ()
    if focus:
        enemies = tuple(focus)
    buildings = [unit for unit in enemies if getattr(unit, "building", False)]
    if buildings:
        # Prefer a command centre; otherwise the last visible enemy building.
        centres = [unit for unit in buildings
                   if _is_command_center(getattr(unit, "type", ""))]
        target = (centres or buildings)[-1]
        return int(target.point.x), int(target.point.y)

    # 地面单位取中点推进；没有可见地面单位但还有空军时，取空军中点，
    # 让自家空军/防空去清残局（heavyInterceptor 之类不能当作看不见）。
    units = [unit for unit in enemies
             if getattr(unit, "point", None) is not None
             and not _unit_is_air(unit)]
    if not units:
        air = [unit for unit in enemies
               if getattr(unit, "point", None) is not None
               and _unit_is_air(unit)]
        if air:
            x = sum(int(unit.point.x) for unit in air) / len(air)
            y = sum(int(unit.point.y) for unit in air) / len(air)
            return _round_half_up(x), _round_half_up(y)
        # Nothing in sight: keep pushing towards the last known enemy
        # position instead of standing still at home.
        if isinstance(hint, (tuple, list)) and len(hint) == 2:
            try:
                return int(hint[0]), int(hint[1])
            except (TypeError, ValueError):
                return None
        return None
    x = sum(int(unit.point.x) for unit in units) / len(units)
    y = sum(int(unit.point.y) for unit in units) / len(units)
    return _round_half_up(x), _round_half_up(y)


def _enemy_base_guess(own, map_data):
    """Best guess at the enemy command centre, for a *strategic* march.

    ``_attack_target`` with only raiders visible returns the centroid of those
    raiders - which are the AI's units near *our* base - so the army shuffles a
    dozen cells from home and never reaches the enemy.  Measured in show28-r43
    (match-25): of 1524 move orders, only 6 came within 50 cells of the enemy
    base at (23,18); the closest ever was 48 cells.  A bot that never marches
    cannot win by elimination.  Skirmish maps are point-symmetric, so the
    mirror of our own command centre across the map is a good base guess
    (Dire_Straight: mirror (20,24) vs the real (23,18)).
    """
    centre = _own_command_center(own)
    if centre is None or not isinstance(map_data, Mapping):
        return None
    width = map_data.get("width")
    height = map_data.get("height")
    if type(width) is not int or type(height) is not int:
        return None
    return (int(width - 1 - centre.point.x), int(height - 1 - centre.point.y))


def _round_half_up(value: float) -> int:
    return int(math.floor(value + 0.5))


# ------------------------------------------------------------------ helpers
def _own_command_center(own):
    centres = [
        unit for unit in own
        if getattr(unit, "building", False)
        and _is_command_center(getattr(unit, "type", ""))
    ]
    if not centres:
        return None
    return min(centres, key=lambda unit: int(unit.unit_id))


def _is_command_center(kind) -> bool:
    return isinstance(kind, str) and "commandcenter" in kind.lower()


def _map_has_water(world) -> bool:
    """地图上有没有可下水的 "~" 水面（海工厂只在有水时考虑）。"""
    if world is None:
        return False
    _width, _height, rows, _resources = world
    return any("~" in row for row in rows or ())


def _read_map(map_data):
    if not isinstance(map_data, Mapping):
        return None
    width = map_data.get("width")
    height = map_data.get("height")
    rows = map_data.get("rows")
    if type(width) is not int or type(height) is not int:
        return None
    if width < 1 or height < 1:
        return None
    if not isinstance(rows, (list, tuple)) or len(rows) != height:
        return None
    if any(not isinstance(row, str) or len(row) != width for row in rows):
        return None

    resources: list[tuple[int, int]] = []
    raw = map_data.get("resources", ())
    if isinstance(raw, (list, tuple)):
        for item in raw:
            if isinstance(item, Mapping):
                x, y = item.get("x"), item.get("y")
            elif isinstance(item, (list, tuple)) and len(item) == 2:
                x, y = item
            else:
                continue
            if type(x) is int and type(y) is int:
                resources.append((x, y))
    return width, height, tuple(rows), resources


def _details(unit):
    values = getattr(unit, "action_details", None) or ()
    return tuple(item for item in values if isinstance(item, Mapping))


def _available(detail) -> bool:
    return detail.get("available", True) is not False


def _action_id(detail):
    value = detail.get("id")
    return value if isinstance(value, str) and value else None


def _target_type(detail):
    value = detail.get("target_type")
    return value if isinstance(value, str) and value else None


def _footprint(detail):
    value = detail.get("footprint")
    if not isinstance(value, Mapping):
        return None
    w, h = value.get("w"), value.get("h")
    ox, oy = value.get("ox", 0), value.get("oy", 0)
    if type(w) is not int or type(h) is not int or w < 1 or h < 1:
        return None
    if type(ox) is not int or type(oy) is not int:
        return None
    return {"w": w, "h": h, "ox": ox, "oy": oy}


def _classify_building(kind):
    return classify_building(kind) if isinstance(kind, str) else None


def _classify_unit(kind):
    return classify_unit(kind) if isinstance(kind, str) else None
