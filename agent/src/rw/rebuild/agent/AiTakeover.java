package rw.rebuild.agent;

import com.corrodinggames.rts.game.n;
import com.corrodinggames.rts.game.units.am;
import com.corrodinggames.rts.gameFramework.l;
import java.lang.reflect.Constructor;
import java.lang.reflect.Field;
import java.lang.reflect.Method;
import java.util.LinkedHashMap;
import java.util.Map;

/**
 * Host-side handover of the local player slot to the game's own skirmish AI.
 *
 * <p>The AI class has the binary name {@code com.corrodinggames.rts.game.a.a}.
 * It cannot be named directly in source because {@code com.corrodinggames.rts.game.a}
 * is also a class (with a field called {@code a}), so javac resolves the first
 * {@code a} as that class. Construction therefore goes through reflection; the
 * resulting object is handled as its public superclass {@link n}.
 *
 * <p>This must run on the game/server thread. In a networked game it is only
 * allowed on the host, because Rusted Warfare runs AI players on the server and
 * broadcasts the resulting unit commands to every client. A client-side swap
 * would only change the local simulation and desync.
 */
final class AiTakeover {
    private static final String AI_CLASS_NAME = "com.corrodinggames.rts.game.a.a";

    /**
     * Player fields that are copied in both directions. Deliberately excludes:
     * k/w (identity and AI flag), x/z (difficulty, handled explicitly),
     * s/t (per-player caches bound to the concrete player object),
     * l/K (final fields).
     */
    private static final String[] COPY_FIELDS = new String[]{
        "r", "o", "p", "q", "D", "m", "n",
        "E", "F", "G", "H", "I", "J",
        "L", "M", "N", "O", "P", "Q", "R", "S", "T", "U", "V",
        "W", "X", "Y", "Z", "aa", "ab", "ac", "ad", "ai", "an", "u", "y",
        "ae", "af", "ak", "al", "am", "at", "au", "av"
    };

    private volatile n human;
    private volatile n ai;
    private int playerId = -1;
    private int humanTeam;
    private int humanDifficulty;
    private Integer humanDifficultyOverride;
    private String humanName;
    private int unitsReassigned;

    boolean active() {
        return this.ai != null;
    }

    n savedHuman() {
        return this.human;
    }

    n currentAi() {
        return this.ai;
    }

    synchronized Map<String, Object> status(l engine) {
        Map<String, Object> result = new LinkedHashMap<String, Object>();
        result.put("status", this.ai != null ? "active" : "inactive");
        if (this.ai != null) {
            result.put("difficulty", Integer.valueOf(this.ai.x));
            result.put("player_id", Integer.valueOf(this.playerId));
        }
        if (engine == null || engine.bX == null) {
            result.put("mode", "unknown");
        } else if (!engine.bX.B || engine.bX.F) {
            result.put("mode", "singleplayer");
        } else if (engine.bX.C) {
            result.put("mode", "host");
        } else {
            result.put("mode", "client");
        }
        if (engine != null) {
            result.put("game_ms", Integer.valueOf(engine.by));
        }
        return result;
    }

    synchronized void reset() {
        this.ai = null;
        this.human = null;
        this.unitsReassigned = 0;
    }

    /**
     * Handles the case where the game moved the local view to another player
     * while the AI owned the slot (normally caused by the AI player being
     * wiped out, see the defeat handler in {@code game.units.h}). The human
     * object is re-registered so the player slot stays valid, remaining units
     * are handed back, and the takeover ends. The game's chosen spectate
     * target ({@code engine.bs}) is left untouched.
     */
    /**
     * If the game moved the local view away from our AI slot while the slot
     * still owns units, put the local view back. This keeps the camera/fog
     * driven by the AI-controlled player instead of a spectate target.
     * Returns true when the view was restored. When the slot has genuinely
     * been wiped out, this returns false and the caller ends the takeover.
     */
    synchronized boolean reassertLocalView(l engine) {
        if (this.ai == null || engine == null) {
            return false;
        }
        if (engine.bs == this.ai) {
            return false;
        }
        if (this.ai.G || !ownsAnyUnit(this.ai)) {
            return false;
        }
        engine.bs = this.ai;
        if (engine.bX != null && engine.bX.z != this.ai) {
            engine.bX.z = this.ai;
        }
        refreshFog(engine);
        return true;
    }

    private static boolean ownsAnyUnit(n player) {
        for (Object entry : am.bE) {
            am unit = (am) entry;
            if (unit.bX == player && !unit.bV) {
                return true;
            }
        }
        return false;
    }

    synchronized Map<String, Object> restoreAfterDefeat(l engine) {
        if (this.ai == null) {
            return null;
        }
        n restored = this.human;
        try {
            if (restored != null) {
                copyPlayerState(this.ai, restored);
                restored.k = -1;
                restored.c(this.playerId, true);
                restored.r = this.humanTeam;
                restored.v = this.humanName != null ? this.humanName : "Player";
                restored.x = this.humanDifficulty;
                restored.z = this.humanDifficultyOverride;
                restored.J();
                this.unitsReassigned = repointUnits(this.ai, restored);
                if (engine != null && engine.bX != null && engine.bX.z == this.ai) {
                    engine.bX.z = restored;
                }
            }
        } catch (Throwable failure) {
            Log.error("ai takeover defeat restore failed", failure);
        } finally {
            this.ai = null;
            this.human = null;
        }
        Map<String, Object> result = new LinkedHashMap<String, Object>();
        result.put("status", "released");
        result.put("reason", "local_player_switched");
        result.put("player_id", Integer.valueOf(this.playerId));
        result.put("units", Integer.valueOf(this.unitsReassigned));
        return result;
    }

    /**
     * Best-effort identity restoration used when the match is ending or being
     * replaced. Never throws and never touches player registration: the match
     * teardown owns that. Its only goal is to leave the network layer pointing
     * at the original human object instead of the transient AI object.
     */
    synchronized void forceRestore(l engine) {
        if (this.ai == null) {
            return;
        }
        n restored = this.human;
        if (restored != null && engine != null && engine.bX != null && engine.bX.z == this.ai) {
            engine.bX.z = restored;
        }
        if (restored != null && engine != null && engine.bs == this.ai) {
            engine.bs = restored;
        }
        reset();
    }

    synchronized Map<String, Object> takeover(l engine, int difficulty) {
        if (this.ai != null) {
            throw new IllegalStateException("ai_takeover_already_active");
        }
        if (engine == null || engine.bL == null) {
            throw new IllegalStateException("no_active_match");
        }
        if (engine.bX == null) {
            throw new IllegalStateException("network_layer_missing");
        }
        if (engine.bs == null) {
            throw new IllegalStateException("no_local_player");
        }
        if (engine.bX.B && !engine.bX.C) {
            throw new IllegalStateException("not_host");
        }
        if (engine.cb != null && engine.cb.j()) {
            throw new IllegalStateException("replay_running");
        }
        if (difficulty < -2 || difficulty > 3) {
            throw new IllegalArgumentException("difficulty_out_of_range");
        }
        n old = engine.bs;
        if (old.w) {
            throw new IllegalStateException("local_player_already_ai");
        }
        if (old.k < 0) {
            throw new IllegalStateException("invalid_player_id");
        }

        this.playerId = old.k;
        this.humanTeam = old.r;
        this.humanDifficulty = old.x;
        this.humanDifficultyOverride = old.z;
        this.humanName = old.v;
        this.unitsReassigned = 0;

        // The AI constructor registers itself at the same player id and marks
        // the old human object as replaced. Nothing else runs between these
        // statements because this method is called from the game thread.
        n created = null;
        try {
            created = constructAi(this.playerId);
            copyPlayerState(old, created);
            created.r = this.humanTeam;
            created.v = this.humanName != null ? this.humanName : "Player";
            created.x = difficulty;
            created.z = Integer.valueOf(difficulty);
            created.J();
            rebuildUnitMix(created);
            this.unitsReassigned = repointUnits(old, created);

            engine.bs = created;
            if (engine.bX.z == old) {
                engine.bX.z = created;
            }
        } catch (RuntimeException failure) {
            rollbackTakeover(engine, old, created);
            throw failure;
        }
        refreshFog(engine);
        this.human = old;
        this.ai = created;
        return describe(engine, "active", difficulty);
    }

    synchronized Map<String, Object> release(l engine) {
        if (this.ai == null) {
            throw new IllegalStateException("ai_takeover_not_active");
        }
        if (engine == null) {
            throw new IllegalStateException("engine_missing");
        }
        if (engine.bs != this.ai) {
            throw new IllegalStateException("ai_player_not_local");
        }
        n restored = this.human;
        if (restored == null) {
            throw new IllegalStateException("saved_player_missing");
        }

        copyPlayerState(this.ai, restored);
        // Re-register the original human object at the same slot so anything
        // that cached it (for example the host's connection handle) is valid.
        restored.k = -1;
        restored.c(this.playerId, true);
        restored.r = this.humanTeam;
        restored.v = this.humanName != null ? this.humanName : "Player";
        restored.x = this.humanDifficulty;
        restored.z = this.humanDifficultyOverride;
        restored.J();
        this.unitsReassigned = repointUnits(this.ai, restored);

        engine.bs = restored;
        if (engine.bX != null && engine.bX.z == this.ai) {
            engine.bX.z = restored;
        }
        refreshFog(engine);
        this.ai = null;
        this.human = null;
        return describe(engine, "released", -1);
    }

    private void rollbackTakeover(l engine, n old, n created) {
        try {
            if (created != null) {
                repointUnits(created, old);
                if (engine != null && engine.bX != null && engine.bX.z == created) {
                    engine.bX.z = old;
                }
                if (engine != null && engine.bs == created) {
                    engine.bs = old;
                }
            }
            old.k = -1;
            old.c(this.playerId, true);
            old.r = this.humanTeam;
            old.v = this.humanName;
            old.x = this.humanDifficulty;
            old.z = this.humanDifficultyOverride;
            old.J();
        } catch (Throwable rollbackFailure) {
            Log.error("ai takeover rollback failed", rollbackFailure);
        } finally {
            this.ai = null;
            this.human = null;
            this.unitsReassigned = 0;
        }
    }

    private static n constructAi(int playerId) {
        try {
            Class<?> aiClass = Class.forName(AI_CLASS_NAME);
            Constructor<?> constructor = aiClass.getConstructor(int.class, boolean.class);
            return (n) constructor.newInstance(Integer.valueOf(playerId), Boolean.TRUE);
        } catch (ClassNotFoundException failure) {
            throw new IllegalStateException("ai_class_missing", failure);
        } catch (NoSuchMethodException failure) {
            throw new IllegalStateException("ai_constructor_missing", failure);
        } catch (ReflectiveOperationException failure) {
            throw new IllegalStateException("ai_constructor_failed", failure);
        } catch (ClassCastException failure) {
            throw new IllegalStateException("ai_class_is_not_a_player", failure);
        }
    }

    private static void rebuildUnitMix(n ai) {
        try {
            Method rebuild = ai.getClass().getMethod("al");
            rebuild.invoke(ai);
        } catch (Throwable failure) {
            // The constructor already ran al() once; a second refresh failing
            // is not fatal, so keep the takeover rather than aborting.
            Log.error("ai unit mix refresh failed", failure);
        }
    }

    private Map<String, Object> describe(l engine, String status, int difficulty) {
        Map<String, Object> result = new LinkedHashMap<String, Object>();
        result.put("status", status);
        if (difficulty >= 0) {
            result.put("difficulty", Integer.valueOf(difficulty));
        }
        result.put("player_id", Integer.valueOf(this.playerId));
        result.put("units", Integer.valueOf(this.unitsReassigned));
        if (engine == null || engine.bX == null) {
            result.put("mode", "unknown");
        } else if (!engine.bX.B || engine.bX.F) {
            result.put("mode", "singleplayer");
        } else if (engine.bX.C) {
            result.put("mode", "host");
        } else {
            result.put("mode", "client");
        }
        if (engine != null) {
            result.put("game_ms", Integer.valueOf(engine.by));
        }
        return result;
    }

    private static void copyPlayerState(n from, n to) {
        for (String name : COPY_FIELDS) {
            try {
                Field field = n.class.getDeclaredField(name);
                field.setAccessible(true);
                field.set(to, field.get(from));
            } catch (NoSuchFieldException failure) {
                throw new IllegalStateException("player_field_missing:" + name, failure);
            } catch (IllegalAccessException failure) {
                throw new IllegalStateException("player_field_inaccessible:" + name, failure);
            }
        }
    }

    /**
     * Moves unit ownership between the two player objects. Unit owners are the
     * only player references stored on game objects ({@code am.bX}).
     */
    private static int repointUnits(n from, n to) {
        int count = 0;
        for (Object entry : am.bE) {
            am unit = (am) entry;
            if (unit.bX == from) {
                unit.bX = to;
                count++;
            }
        }
        return count;
    }

    private static void refreshFog(l engine) {
        if (engine.bW != null) {
            engine.bW.O = true;
        }
    }
}
