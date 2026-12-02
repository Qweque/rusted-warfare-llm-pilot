package rw.rebuild.agent;

import com.corrodinggames.rts.gameFramework.l;
import java.util.LinkedHashMap;
import java.util.Map;

final class GameRuntime implements MatchProvider {
    private final boolean allowMultiplayer;
    private NdjsonServer server;
    private GameCommands commands;
    private AdminControl admin;
    private final AiTakeover takeover = new AiTakeover();
    private volatile GameTickObject tickObject;
    private java.lang.reflect.Field logicQueueField;
    private volatile String matchId;
    private Object activeMap;
    private Object localTeam;
    private long matchCounter;
    private long currentSeq;
    private int lastTick = -1;
    private int lastGameMs = -1;
    private long lastSnapshotMs = Long.MIN_VALUE;
    private long snapshotMs = 1000L;
    private long seenConnectionVersion = -1;
    private boolean mapDirty = true;
    private volatile String pendingMissionPath;
    private volatile long pendingMissionSince;
    private volatile long autoDismissUntil;
    private long lastDismissAttempt;

    GameRuntime() {
        this(false);
    }

    GameRuntime(boolean allowMultiplayer) {
        this.allowMultiplayer = allowMultiplayer;
    }

    /** Minimum spacing between observation snapshots (default 1000 ms). */
    void setSnapshotMs(long milliseconds) {
        this.snapshotMs = milliseconds < 33L ? 33L : milliseconds;
    }

    long snapshotIntervalMs() {
        return this.snapshotMs;
    }

    void attach(NdjsonServer server) {
        this.server = server;
        this.commands = new GameCommands(this);
    }

    void attachAdmin(AdminControl adminControl) {
        this.admin = adminControl;
    }

    boolean aiTakeoverActive() {
        return takeover.active();
    }

    @Override
    public String currentMatchId() {
        return matchId;
    }

    @Override
    public boolean multiplayerAllowed() {
        return allowMultiplayer;
    }

    long currentSeq() {
        return currentSeq;
    }

    NdjsonServer server() {
        return server;
    }

    void start() {
        Thread thread = new Thread(new Runnable() {
            @Override
            public void run() {
                bootstrapLoop();
            }
        }, "rw-rebuild-bootstrap");
        thread.setDaemon(true);
        thread.start();
    }

    private void bootstrapLoop() {
        while (true) {
            try {
                ensureTickScheduled();
            } catch (Throwable failure) {
                Log.error("bootstrap failed", failure);
            }
            try {
                Thread.sleep(250);
            } catch (InterruptedException interrupted) {
                Thread.currentThread().interrupt();
                return;
            }
        }
    }

    private void ensureTickScheduled() throws Exception {
        if (server == null) {
            return;
        }
        l engine = l.B();
        if (engine == null) {
            return;
        }
        java.util.concurrent.ConcurrentLinkedQueue<Runnable> queue = logicQueue(engine);
        synchronized (this) {
            if (tickObject != null && tickObject.attachedAndCurrent(engine, queue)) {
                return;
            }
            if (tickObject != null) {
                tickObject.stop();
            }
            tickObject = new GameTickObject(this, engine, queue);
            queue.offer(tickObject);
            Log.info("game-thread callback scheduled");
        }
    }

    @SuppressWarnings("unchecked")
    private java.util.concurrent.ConcurrentLinkedQueue<Runnable> logicQueue(l engine) throws Exception {
        if (logicQueueField == null) {
            logicQueueField = Class.forName("com.corrodinggames.rts.game.i").getDeclaredField("k");
            logicQueueField.setAccessible(true);
        }
        Object queue = logicQueueField.get(engine);
        if (!(queue instanceof java.util.concurrent.ConcurrentLinkedQueue)) {
            throw new IllegalStateException("game logic queue has an unexpected type");
        }
        return (java.util.concurrent.ConcurrentLinkedQueue<Runnable>) queue;
    }

    void tickCallbackStopped(GameTickObject callback) {
        if (tickObject == callback) {
            tickObject = null;
        }
    }

    void onGameTick() {
        l engine = l.B();
        if (engine == null) {
            return;
        }
        try {
            if (!synchronizeMatch(engine)) {
                drainAdmin(engine);
                startPendingMission(engine);
                maybeAutoDismiss();
                return;
            }
            commands.observe(engine);
            emitState(engine);
            drainCommands(engine);
            drainAdmin(engine);
            startPendingMission(engine);
            maybeAutoDismiss();
            lastTick = engine.bx;
            lastGameMs = engine.by;
        } catch (Throwable failure) {
            Log.error("game tick failed", failure);
        }
    }

    /**
     * Second half of a mission start: the level options document is opened on
     * one tick and started on a later one.  The game's own Start button does
     * the same two steps; loadConfigAndStartNew reads the active document, so
     * the document must exist before it is called.
     */
    private void startPendingMission(l engine) {
        String path = pendingMissionPath;
        if (path == null || System.currentTimeMillis() - pendingMissionSince < 400L) {
            return;
        }
        pendingMissionPath = null;
        try {
            Object root = root();
            if (root == null) {
                Log.error("mission start failed: script engine missing", null);
                return;
            }
            root.getClass().getMethod("loadConfigAndStartNew", String.class)
                .invoke(root, path);
            // A mission shows a briefing popup a moment after loading, and the
            // game stays paused until it is closed.  Watch for it briefly.
            this.autoDismissUntil = System.currentTimeMillis() + 20000L;
            Log.info("mission start dispatched: " + path);
        } catch (Throwable failure) {
            Log.error("mission start failed: " + path, failure);
        }
    }

    private boolean synchronizeMatch(l engine) {
        if (engine.bL == null || engine.bs == null) {
            if (activeMap != null) {
                commands.reset(engine, "match_ended");
                takeover.forceRestore(engine);
                activeMap = null;
                localTeam = null;
                matchId = null;
                currentSeq = 0;
                lastTick = -1;
                lastGameMs = -1;
                mapDirty = true;
            }
            return false;
        }
        boolean changed = activeMap == null || activeMap != engine.bL || localTeam != engine.bs
            || engine.bx < lastTick || engine.by < lastGameMs;
        if (!changed) {
            return true;
        }
        if (takeover.active() && engine.bs != takeover.currentAi()
            && activeMap == engine.bL && engine.bx >= lastTick && engine.by >= lastGameMs) {
            if (takeover.reassertLocalView(engine)) {
                // The slot is still alive; keep the local camera/fog on it
                // instead of letting the game leave us spectating an ally.
                localTeam = engine.bs;
                Log.info("ai takeover: local view restored to AI slot id=" + engine.bs.k);
                return true;
            }
            // The game moved the local view away from our AI slot (normally the
            // AI player was wiped out and the game switched to a spectate
            // target). End the takeover without treating this as a new match.
            Map<String, Object> ended = takeover.restoreAfterDefeat(engine);
            localTeam = engine.bs;
            Log.info("ai takeover ended: local player switched to id=" + engine.bs.k);
            if (ended != null) {
                Map<String, Object> event = new LinkedHashMap<String, Object>();
                event.put("type", "ai_takeover");
                event.put("match_id", matchId);
                event.put("seq", Long.valueOf(currentSeq));
                event.put("player_id", Integer.valueOf(engine.bs.k));
                event.putAll(ended);
                server.send(Json.write(event));
            }
            return true;
        }
        commands.reset(engine, "match_changed");
        takeover.forceRestore(engine);
        activeMap = engine.bL;
        localTeam = engine.bs;
        matchCounter++;
        matchId = "match-" + matchCounter;
        currentSeq = 1;
        lastSnapshotMs = Long.MIN_VALUE;
        mapDirty = true;
        Map<String, Object> event = new LinkedHashMap<String, Object>();
        event.put("type", "match");
        event.put("match_id", matchId);
        event.put("seq", Long.valueOf(currentSeq));
        event.put("game_s", Long.valueOf(gameSeconds(engine)));
        event.put("game_ms", Integer.valueOf(engine.by));
        event.put("tick", Integer.valueOf(engine.bx));
        event.put("cleared", new String[]{"request_ids", "pending_commands", "delegation"});
        server.send(Json.write(event));
        return true;
    }

    /**
     * Handles one file-based admin request per game tick. Runs on the game
     * thread so the player swap happens between simulation steps.
     */
    private void drainAdmin(l engine) {
        if (admin == null) {
            return;
        }
        for (int i = 0; i < 4; i++) {
            String request = admin.poll();
            if (request == null) {
                return;
            }
            Map<String, Object> result;
            String status;
            try {
                result = applyAdmin(engine, request);
                localTeam = engine.bs;
                status = "AI_TAKEOVER ok command=" + request + " " + flatten(result);
            } catch (Throwable failure) {
                Log.error("ai takeover request failed: " + request, failure);
                String reason = failure.getMessage() == null ? failure.getClass().getSimpleName() : failure.getMessage();
                result = null;
                status = "AI_TAKEOVER error command=" + request + " reason=" + reason;
            }
            if (admin != null) {
                admin.status(status);
            }
            if (result != null) {
                Map<String, Object> event = new LinkedHashMap<String, Object>();
                event.put("type", "ai_takeover");
                event.put("match_id", matchId);
                event.putAll(result);
                server.send(Json.write(event));
            }
        }
    }

    private Map<String, Object> applyAdmin(l engine, String request) throws Exception {
        String[] parts = request.trim().split("\\s+");
        String verb = parts.length > 0 ? parts[0] : "";
        if ("takeover".equals(verb)) {
            if (engine.bX != null && engine.bX.B && !engine.bX.F && !allowMultiplayer) {
                throw new IllegalStateException("multiplayer_disabled");
            }
            int difficulty = 3;
            if (parts.length > 1) {
                difficulty = Integer.parseInt(parts[1]);
            }
            return takeover.takeover(engine, difficulty);
        }
        if ("release".equals(verb)) {
            return takeover.release(engine);
        }
        if ("status".equals(verb)) {
            return takeover.status(engine);
        }
        if ("startmission".equals(verb)) {
            String path = request.trim().substring("startmission".length()).trim();
            return startMission(engine, path);
        }
        if ("startskirmish".equals(verb)) {
            String rest = request.trim().substring("startskirmish".length()).trim();
            return startSkirmish(rest);
        }
        if ("speed".equals(verb)) {
            return setGameSpeed(engine, parts);
        }
        if ("teams".equals(verb)) {
            return StateSnapshots.teams(engine);
        }
        if ("dump".equals(verb)) {
            // Read-only whole-map dump of one team, used to study the built-in
            // AI's building layout and army orders (ignores fog).
            if (parts.length < 2) {
                throw new IllegalArgumentException("dump_team_missing");
            }
            return StateSnapshots.dump(engine, Integer.parseInt(parts[1]));
        }
        if ("dumpai".equals(verb)) {
            // Read-only view of the built-in AI's own task list: the building
            // each builder is trying to place and how many units an attack
            // group still wants.  Nothing is written to the AI.
            if (parts.length < 2) {
                throw new IllegalArgumentException("dumpai_team_missing");
            }
            return AiIntent.dump(engine, Integer.parseInt(parts[1]));
        }
        if ("ui".equals(verb)) {
            return uiStatus(engine);
        }
        if ("dismiss".equals(verb)) {
            Map<String, Object> result = new LinkedHashMap<String, Object>();
            Object root = root();
            result.put("closed", Boolean.valueOf(root != null && dismissPopup(root)));
            return result;
        }
        if ("menu".equals(verb)) {
            return showMainMenu();
        }
        throw new IllegalArgumentException("unknown_admin_request:" + request);
    }

    /**
     * Starts one of the built-in single-player missions ("Missions" in the
     * menu) through the same path the level options Start button uses: open
     * the options document for that map, then start it on a later tick.
     * Opening the document also makes the game close the menu document and
     * leave the paused menu state, which a direct engine call does not do.
     *
     * <p>Only paths under {@code maps/normal/} are accepted so this local
     * admin channel cannot be pointed at arbitrary files.
     */
    private Map<String, Object> startMission(l engine, String path) throws Exception {
        if (!path.startsWith("maps/normal/") || !path.endsWith(".tmx") || path.contains("..")) {
            throw new IllegalArgumentException("mission_path_not_allowed");
        }
        Object root = root();
        if (root != null) {
            Class<?> rootClass = root.getClass();
            rootClass.getMethod("open", String.class, Object.class)
                .invoke(root, "levelOptions.rml", path);
            rootClass.getMethod("setValueById", String.class, String.class)
                .invoke(root, "aiDifficulty", "3");
            this.pendingMissionPath = path;
            this.pendingMissionSince = System.currentTimeMillis();
            Map<String, Object> result = new LinkedHashMap<String, Object>();
            result.put("status", "mission_options_opened");
            result.put("map", path);
            return result;
        }
        // Fallback: no script engine yet, use the mission branch directly.
        Class<?> starter = Class.forName("com.corrodinggames.rts.appFramework.i");
        java.lang.reflect.Method start = starter.getMethod("a", String.class,
            boolean.class, int.class, int.class, boolean.class, boolean.class);
        start.invoke(null, path, Boolean.FALSE, Integer.valueOf(0), Integer.valueOf(0),
            Boolean.FALSE, Boolean.FALSE);
        Map<String, Object> result = new LinkedHashMap<String, Object>();
        result.put("status", "mission_start_requested_direct");
        result.put("map", path);
        return result;
    }

    /**
     * Starts a skirmish against built-in AIs through the same options document
     * the lobby uses: {@code startskirmish <aiCount> <difficulty> <map path>
     * [teams=<n>]}.  {@code aiTeams=1} ("vs all") is the default, so
     * {@code 5 3} on a six-player map is one human vs five Impossible AIs.
     * The optional trailing {@code teams=} token selects the lobby's
     * {@code aiTeams} option: 1 "vs all", 2 "1 ally vs all", 3 "2 ally vs
     * all", 4 "3 ally vs all", 5 "free for all".  Equal teams therefore need
     * {@code aiCount = 2 * (teams - 1) + 1}, e.g. {@code 3 3 <map> teams=2}
     * is a fair 2v2.  The map path keeps its spaces, so the two numbers are
     * parsed from the front and only a trailing {@code teams=<n>} token is
     * split off the remainder.
     */
    private Map<String, Object> startSkirmish(String request) throws Exception {
        String[] head = request.split("\\s+", 3);
        if (head.length < 3) {
            throw new IllegalArgumentException("skirmish_arguments_missing");
        }
        int aiCount = Integer.parseInt(head[0]);
        int difficulty = Integer.parseInt(head[1]);
        String rest = head[2].trim();
        int teams = 1;
        int lastSpace = rest.lastIndexOf(' ');
        if (lastSpace > 0) {
            String tail = rest.substring(lastSpace + 1).trim();
            if (tail.startsWith("teams=")) {
                teams = Integer.parseInt(tail.substring("teams=".length()));
                rest = rest.substring(0, lastSpace).trim();
            }
        }
        String path = rest;
        if (aiCount < 1 || aiCount > 7) {
            throw new IllegalArgumentException("skirmish_ai_count_out_of_range");
        }
        if (difficulty < -2 || difficulty > 3) {
            throw new IllegalArgumentException("skirmish_difficulty_out_of_range");
        }
        if (teams < 1 || teams > 5) {
            throw new IllegalArgumentException("skirmish_teams_out_of_range");
        }
        if (teams > 1 && aiCount != 2 * (teams - 1) + 1) {
            throw new IllegalArgumentException("skirmish_teams_not_balanced");
        }
        if (!path.startsWith("maps/skirmish/") || !path.endsWith(".tmx") || path.contains("..")) {
            throw new IllegalArgumentException("skirmish_path_not_allowed");
        }
        Object root = root();
        if (root == null) {
            throw new IllegalStateException("script_engine_missing");
        }
        Class<?> rootClass = root.getClass();
        rootClass.getMethod("open", String.class, Object.class)
            .invoke(root, "levelOptions.rml", path);
        rootClass.getMethod("setValueById", String.class, String.class)
            .invoke(root, "aiDifficulty", String.valueOf(difficulty));
        rootClass.getMethod("setValueById", String.class, String.class)
            .invoke(root, "numberOfAIs", String.valueOf(aiCount));
        rootClass.getMethod("setValueById", String.class, String.class)
            .invoke(root, "aiTeams", String.valueOf(teams));
        this.pendingMissionPath = path;
        this.pendingMissionSince = System.currentTimeMillis();
        Map<String, Object> result = new LinkedHashMap<String, Object>();
        result.put("status", "skirmish_options_opened");
        result.put("map", path);
        result.put("ai_count", Integer.valueOf(aiCount));
        result.put("difficulty", Integer.valueOf(difficulty));
        result.put("teams", Integer.valueOf(teams));
        return result;
    }

    /**
     * Sets the single-player game speed multiplier: the same {@code l.bt}
     * float the "Game Speed (Single player)" / "Faster" keys cycle through
     * (1x, 2x, ... 64x).  The field itself has no cap, so this accepts up to
     * 200x for fast training runs; 0.1 is the floor so a typo cannot freeze
     * the instance.
     */
    private Map<String, Object> setGameSpeed(l engine, String[] parts) throws Exception {
        if (parts.length < 2) {
            throw new IllegalArgumentException("speed_value_missing");
        }
        float value = Float.parseFloat(parts[1]);
        if (!(value >= 0.1f) || value > 200.0f) {
            throw new IllegalArgumentException("speed_out_of_range");
        }
        java.lang.reflect.Field field = engine.getClass().getField("bt");
        float previous = field.getFloat(engine);
        field.setFloat(engine, value);
        Map<String, Object> result = new LinkedHashMap<String, Object>();
        result.put("status", "speed_set");
        result.put("previous", Float.valueOf(previous));
        result.put("speed", Float.valueOf(value));
        return result;
    }

    private void maybeAutoDismiss() {
        long now = System.currentTimeMillis();
        if (now >= autoDismissUntil || now - lastDismissAttempt < 300L) {
            return;
        }
        lastDismissAttempt = now;
        try {
            Object root = root();
            if (root != null && dismissPopup(root)) {
                autoDismissUntil = 0L;
                Log.info("mission briefing popup dismissed");
            }
        } catch (Throwable failure) {
            Log.error("dismiss popup failed", failure);
        }
    }

    private static boolean dismissPopup(Object root) throws Exception {
        Class<?> rootClass = root.getClass();
        Object popup = rootClass.getMethod("getAlertOrPopup").invoke(root);
        if (popup == null) {
            return false;
        }
        Object closed = rootClass.getMethod("closePopup").invoke(root);
        if (!Boolean.TRUE.equals(closed)) {
            closed = rootClass.getMethod("closeAlertOnly").invoke(root);
        }
        return Boolean.TRUE.equals(closed);
    }

    /** Reports which menu document and popup are showing, plus match state. */
    private static Map<String, Object> uiStatus(l engine) {
        Map<String, Object> result = new LinkedHashMap<String, Object>();
        result.put("in_match", Boolean.valueOf(engine.bL != null));
        result.put("player_id", Integer.valueOf(engine.bs == null ? -1 : engine.bs.k));
        result.put("game_ms", Integer.valueOf(engine.by));
        try {
            Object root = root();
            if (root != null) {
                Class<?> rootClass = root.getClass();
                result.put("document", rootClass.getMethod("getCurrentDocumentPath")
                    .invoke(root));
                try {
                    result.put("popup_present", Boolean.valueOf(
                        rootClass.getMethod("getAlertOrPopup").invoke(root) != null));
                } catch (Throwable failure) {
                    result.put("popup_error", failure.toString());
                }
            }
        } catch (Throwable failure) {
            result.put("ui_error", failure.toString());
        }
        return result;
    }

    private static Map<String, Object> showMainMenu() throws Exception {
        Object root = root();
        if (root == null) {
            throw new IllegalStateException("script_engine_missing");
        }
        root.getClass().getMethod("showMainMenu").invoke(root);
        Map<String, Object> result = new LinkedHashMap<String, Object>();
        result.put("status", "main_menu_requested");
        return result;
    }

    private static Object root() throws Exception {
        Class<?> engineClass = Class.forName("com.corrodinggames.librocket.scripts.ScriptEngine");
        Object scriptEngine = engineClass.getMethod("getInstance").invoke(null);
        if (scriptEngine == null) {
            return null;
        }
        return engineClass.getMethod("getRootNoCheck").invoke(scriptEngine);
    }

    private static String flatten(Map<String, Object> map) {
        StringBuilder builder = new StringBuilder();
        if (map == null) {
            return "";
        }
        for (Map.Entry<String, Object> entry : map.entrySet()) {
            if (builder.length() > 0) {
                builder.append(' ');
            }
            builder.append(entry.getKey()).append('=').append(entry.getValue());
        }
        return builder.toString();
    }

    private void emitState(l engine) {
        long connection = server.connectionVersion();
        boolean connectionChanged = connection != seenConnectionVersion;
        if (server.hasClient() && (mapDirty || connectionChanged)) {
            currentSeq++;
            try {
                server.send(StateSnapshots.map(engine, matchId, currentSeq));
            } catch (Throwable failure) {
                Map<String, Object> error = new LinkedHashMap<String, Object>();
                error.put("type", "map");
                error.put("complete", Boolean.FALSE);
                error.put("match_id", matchId);
                error.put("seq", Long.valueOf(currentSeq));
                error.put("error", "map_observation_failed");
                server.send(Json.write(error));
                Log.error("map observation failed", failure);
            }
            mapDirty = false;
            lastSnapshotMs = Long.MIN_VALUE;
        }
        long gameMs = engine.by;
        boolean snapshotDue = lastSnapshotMs == Long.MIN_VALUE
            || gameMs < lastSnapshotMs
            || gameMs - lastSnapshotMs >= snapshotMs;
        // 发送队列积压时跳过这一帧快照：100x 下满编一帧就有 ~190KB，
        // 客户端解析跟不上时无界排队会把 1GB 堆撑爆（12:13 OOM）。
        boolean congested = server.pendingOutbound() > 8;
        if (server.hasClient() && !congested && (connectionChanged || snapshotDue)) {
            currentSeq++;
            server.send(StateSnapshots.snapshot(engine, matchId, currentSeq,
                commands.delegatedIds()));
            lastSnapshotMs = gameMs;
        }
        seenConnectionVersion = connection;
    }

    private void drainCommands(l engine) {
        // 每帧处理上限；按单位拆分的移动指令在 100x 下很容易堆到几百条。
        for (int i = 0; i < 512; i++) {
            NdjsonServer.InboundLine line = server.poll();
            if (line == null) {
                return;
            }
            commands.handle(engine, line);
        }
    }

    void malformed(l engine, String error, String matchAtRead) {
        receipt(null, engine, "failed", 0, error, null, matchAtRead);
    }

    void receipt(CommandRequest request, l engine, String stage, int acceptedCount,
        String error, Map<String, Object> detail) {
        receipt(request, engine, stage, acceptedCount, error, detail, matchId);
    }

    void receipt(CommandRequest request, l engine, String stage, int acceptedCount,
        String error, Map<String, Object> detail, String receiptMatch) {
        Map<String, Object> line = new LinkedHashMap<String, Object>();
        line.put("type", "receipt");
        line.put("request_id", request == null ? null : request.requestId);
        line.put("task_id", request == null ? null : request.taskId);
        line.put("actor", request == null ? null : request.actor);
        line.put("verb", request == null ? null : request.verb);
        line.put("match_id", receiptMatch);
        line.put("stage", stage);
        line.put("game_s", Long.valueOf(gameSeconds(engine)));
        line.put("game_ms", Integer.valueOf(engine.by));
        line.put("tick", Integer.valueOf(engine.bx));
        line.put("base_seq", request == null ? null : Long.valueOf(request.baseSeq));
        line.put("valid_until", request == null ? null : Long.valueOf(request.validUntil));
        line.put("accepted_count", Integer.valueOf(acceptedCount));
        if (error != null) {
            line.put("error", error);
        }
        if (detail != null) {
            line.put("detail", detail);
        }
        server.send(Json.write(line));
    }

    static long gameSeconds(l engine) {
        return Math.max(0, engine.by) / 1000L;
    }
}
