"""Unit stats taken from Rusted Warfare's own .ini files.

Source: ``D:/SteamLibrary/steamapps/common/Rusted Warfare/assets/units``.

Verified rules (2026-11-28 read-through)
---------------------------------------
* The game runs at 30 ticks/s.  ``shootDelay`` is in ticks, ``moveSpeed`` is
  world units per tick, ``maxAttackRange`` is world units.
* ``generation_resources: credits=8`` means **8 credits per second**.  The file
  comment ``#price per credit: $87`` on a 700-credit extractor confirms it
  (700 / 8 = 87.5).
* Construction / production time is ``1 / (buildSpeed * 30)`` seconds.  Proof:
  fabricatorT1's upgrade to T2 has ``buildSpeed: 65.6s`` and the rate form
  ``0.0005`` gives 1/(0.0005*30) = 66.7 s.  The same formula is used below for
  every building and unit.
* Prices for tiers are cumulative: extractorT1 700 + upgrade 1400 = 2100 (which
  is exactly extractorT2's listed price); + 4000 = 6100 (extractorT3).
* Artillery does ``areaDamage: 80`` in ``areaRadius: 45`` plus 1 direct damage;
  it is modelled as 80 splash damage.

Values added for real-game parity (2026-11-29)
---------------------------------------------
* ``mechFactory.ini``: price 1000, maxHp 1800, buildSpeed 0.0010.
* ``helicopter.ini``: price 700, hp 150, directDamage 17, range 130,
  shootDelay 60, moveSpeed 1.8/tick, buildSpeed 0.0012, attacks air and land.
* ``scout.ini``: price 700, hp 350, directDamage 17, range 110, shootDelay 50,
  moveSpeed 1.0/tick, buildSpeed 0.0015, attacks air and land.
* ``turret_antiair.ini``: price 600, hp 800, directDamage 60, range 250,
  shootDelay 80, air only.
* ``airFactory`` is compiled inside ``game-lib.jar`` (no .ini on disk); its
  price ($1000) and hp (1000) come from ``assets/gui/help_unitstats.rml``.
  Build time assumes the same buildSpeed as ``mechFactory`` (0.0010).
* ``repairBay`` has no .ini either; ``help_unitstats.rml`` gives price $1500
  and hp 1000 (the task fixes a 3x3 footprint).  Build time is assumed 0.0010.

Abstractions that remain (documented, not hidden)
-------------------------------------------------
* ``fabricator`` in the files is a stationary 2 credits/s structure.  The macro
  simulator instead uses one mobile ``builder`` unit (the game's builder job),
  because the real mobile builder is a tech-2 unit and the sim does not model
  the tech-2 economy.  Builders do not produce income here.
* Only one base per side and one resource type; no naval, no transports, no
  reclaim.  Air is modelled as straight-line movement (the sim has no terrain)
  and can only be shot by anti-air-capable hulls/turrets.  Repair bays heal.
  Observations are fog-limited (see ``sim.py``).
"""

from dataclasses import dataclass

TICKS_PER_SECOND = 30.0


def secs(build_speed):
    """Construction time in seconds from an .ini buildSpeed rate."""
    return 1.0 / (build_speed * TICKS_PER_SECOND)


@dataclass(frozen=True)
class UnitStats:
    name: str
    price: int
    hp: float
    damage: float = 0.0
    attack_range: float = 0.0
    cooldown: float = 0.0  # seconds between shots
    speed: float = 0.0  # world units per second
    build_time: float = 0.0  # seconds to construct / produce
    is_building: bool = False
    income: float = 0.0  # credits per second (extractors only)
    sight: float = 350.0
    radius: float = 10.0
    tier: int = 1
    upgrade_to: str = ""
    upgrade_price: int = 0
    upgrade_time: float = 0.0
    splash: float = 0.0  # area damage on impact
    splash_radius: float = 0.0
    is_air: bool = False  # flying hull: untargetable by ground-only weapons
    can_attack_air: bool = False
    can_attack_ground: bool = True


def _stats(**kwargs):
    return UnitStats(**kwargs)


UNITS = {
    # Mobile builder (game: ``builder`` job / mechEngineer, buildSpeed 0.0008).
    "builder": _stats(
        name="builder", price=2200, hp=500, speed=0.85 * TICKS_PER_SECOND,
        sight=260.0, radius=19.0,
    ),
    # ------------------------------------------------------------- extractors
    # credits=8/12/20 per second, buildSpeed 0.0010 / upgrade 0.0006 / 0.0003.
    "extractor": _stats(
        name="extractor", price=700, hp=800, build_time=secs(0.0010),
        is_building=True, income=8.0, sight=240.0, radius=18.0, tier=1,
        upgrade_to="extractor2", upgrade_price=1400, upgrade_time=secs(0.0006),
    ),
    "extractor2": _stats(
        name="extractor2", price=2100, hp=1000, build_time=secs(0.0010),
        is_building=True, income=12.0, sight=240.0, radius=18.0, tier=2,
        upgrade_to="extractor3", upgrade_price=4000, upgrade_time=secs(0.0003),
    ),
    "extractor3": _stats(
        name="extractor3", price=6100, hp=2000, build_time=secs(0.0010),
        is_building=True, income=20.0, sight=240.0, radius=18.0, tier=3,
    ),
    # -------------------------------------------------------------- factories
    # mechFactory buildSpeed 0.0010, T2 upgrade 0.0005, hp 1800 -> 3100.
    "factory": _stats(
        name="factory", price=1000, hp=1800, build_time=secs(0.0010),
        is_building=True, sight=260.0, radius=35.0, tier=1,
        upgrade_to="factory2", upgrade_price=5000, upgrade_time=secs(0.0005),
    ),
    "factory2": _stats(
        name="factory2", price=6000, hp=3100, build_time=secs(0.0010),
        is_building=True, sight=260.0, radius=35.0, tier=2,
    ),
    # Air factory: compiled (help_unitstats.rml: $1000, hp 1000), buildSpeed
    # assumed 0.0010 like mechFactory (no .ini on this install).
    "airfactory": _stats(
        name="airfactory", price=1000, hp=1000, build_time=secs(0.0010),
        is_building=True, sight=260.0, radius=35.0, tier=1,
    ),
    # mech_factory/mechFactory.ini: price 1000, maxHp 1800, buildSpeed 0.0010.
    "mechfactory": _stats(
        name="mechfactory", price=1000, hp=1800, build_time=secs(0.0010),
        is_building=True, sight=260.0, radius=35.0, tier=1,
    ),
    # Repair bay: no .ini; help_unitstats.rml gives $1500 / hp 1000, 3x3
    # footprint (radius ~30 world units).  Build time assumed 0.0010.
    "repairbay": _stats(
        name="repairbay", price=1500, hp=1000, build_time=secs(0.0010),
        is_building=True, sight=240.0, radius=30.0, tier=1,
    ),
    # ---------------------------------------------------------------- turrets
    # turret_t1: range 165, shootDelay 30, damage 41, hp 700.
    # turret_t2_gun: range 185, shootDelay 20, damage 44, hp 1100.
    "turret": _stats(
        name="turret", price=500, hp=700, damage=41.0, attack_range=165.0,
        cooldown=30.0 / TICKS_PER_SECOND, build_time=secs(0.0008),
        is_building=True, sight=200.0, radius=16.0, tier=1,
        upgrade_to="turret2", upgrade_price=1000, upgrade_time=secs(0.0010),
    ),
    "turret2": _stats(
        name="turret2", price=1500, hp=1100, damage=44.0, attack_range=185.0,
        cooldown=20.0 / TICKS_PER_SECOND, build_time=secs(0.0008),
        is_building=True, sight=210.0, radius=16.0, tier=2,
    ),
    # turret_antiair.ini: $600, hp 800, damage 60, range 250, shootDelay 80;
    # air only (canAttackLandUnits: false).
    "antiair": _stats(
        name="antiair", price=600, hp=800, damage=60.0, attack_range=250.0,
        cooldown=80.0 / TICKS_PER_SECOND, build_time=secs(0.0008),
        is_building=True, sight=250.0, radius=16.0, tier=1,
        can_attack_air=True, can_attack_ground=False,
    ),
    # ------------------------------------------------------------------- army
    # artillery: 290 range, shootDelay 240, areaDamage 80 / radius 45.
    "artillery": _stats(
        name="artillery", price=900, hp=140, damage=80.0, attack_range=290.0,
        cooldown=240.0 / TICKS_PER_SECOND, speed=0.9 * TICKS_PER_SECOND,
        build_time=secs(0.0014), sight=400.0, radius=18.0,
        splash=80.0, splash_radius=45.0,
    ),
    # tank: 130 range, shootDelay 75, damage 25, hp 210, moveSpeed 1.1/tick.
    "tank": _stats(
        name="tank", price=350, hp=210, damage=25.0, attack_range=130.0,
        cooldown=75.0 / TICKS_PER_SECOND, speed=1.1 * TICKS_PER_SECOND,
        build_time=secs(0.0020), sight=350.0, radius=11.0,
    ),
    # helicopter.ini: $700, hp 150, damage 17, range 130, shootDelay 60,
    # moveSpeed 1.8/tick, buildSpeed 0.0012; attacks air and ground.
    "helicopter": _stats(
        name="helicopter", price=700, hp=150, damage=17.0, attack_range=130.0,
        cooldown=60.0 / TICKS_PER_SECOND, speed=1.8 * TICKS_PER_SECOND,
        build_time=secs(0.0012), sight=300.0, radius=15.0,
        is_air=True, can_attack_air=True, can_attack_ground=True,
    ),
    # scout.ini: $700, hp 350, damage 17, range 110, shootDelay 50,
    # moveSpeed 1.0/tick, buildSpeed 0.0015, fog sight 22 cells; air+ground.
    "scout": _stats(
        name="scout", price=700, hp=350, damage=17.0, attack_range=110.0,
        cooldown=50.0 / TICKS_PER_SECOND, speed=1.0 * TICKS_PER_SECOND,
        build_time=secs(0.0015), sight=22.0 * 20.0, radius=11.0,
        can_attack_air=True, can_attack_ground=True,
    ),
}

BUILDABLE = ("extractor", "factory", "turret", "airfactory", "mechfactory",
             "repairbay")
BUILDING_KINDS = (
    "extractor", "extractor2", "extractor3",
    "factory", "factory2", "airfactory", "mechfactory", "repairbay",
    "turret", "turret2", "antiair",
)
PRODUCIBLE = ("tank", "artillery", "helicopter", "scout")


def upgrade_of(kind):
    """Return (next_kind, price, seconds) or None."""
    stats = UNITS.get(kind)
    if stats is None or not stats.upgrade_to:
        return None
    return stats.upgrade_to, stats.upgrade_price, stats.upgrade_time
