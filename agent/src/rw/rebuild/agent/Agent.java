package rw.rebuild.agent;

import java.lang.instrument.Instrumentation;

public final class Agent {
    private static boolean started;

    private Agent() {
    }

    public static synchronized void premain(String args, Instrumentation instrumentation) {
        if (started) {
            return;
        }
        started = true;
        try {
            String logPath = "rw-rebuild-agent.log";
            String adminDir = null;
            int port = 41234;
            boolean allowMultiplayer = false;
            long snapshotMs = 1000L;
            if (args != null && !args.trim().isEmpty()) {
                for (String entry : args.split(",")) {
                    int split = entry.indexOf('=');
                    if (split <= 0) {
                        continue;
                    }
                    String key = entry.substring(0, split).trim();
                    String value = entry.substring(split + 1).trim();
                    if ("log".equals(key)) {
                        logPath = value;
                    } else if ("port".equals(key)) {
                        port = Integer.parseInt(value);
                    } else if ("allowMultiplayer".equals(key)) {
                        allowMultiplayer = Boolean.parseBoolean(value);
                    } else if ("adminDir".equals(key)) {
                        adminDir = value;
                    } else if ("snapshotMs".equals(key)) {
                        snapshotMs = Long.parseLong(value);
                    }
                }
            }
            Log.init(logPath);
            if (adminDir == null || adminDir.isEmpty()) {
                java.io.File parent = new java.io.File(logPath).getAbsoluteFile().getParentFile();
                adminDir = parent != null ? parent.getPath() : ".";
            }
            GameRuntime runtime = new GameRuntime(allowMultiplayer);
            runtime.setSnapshotMs(snapshotMs);
            NdjsonServer server = new NdjsonServer(port, runtime);
            runtime.attach(server);
            if (!server.start()) {
                Log.error("NDJSON bind failed; game-thread command entry was not started", null);
                return;
            }
            AdminControl admin = new AdminControl(adminDir);
            admin.start();
            runtime.attachAdmin(admin);
            runtime.start();
            Log.info("premain complete; loopback port=" + port + "; adminDir=" + adminDir
                + "; snapshotMs=" + runtime.snapshotIntervalMs());
        } catch (Throwable failure) {
            Log.error("premain failed", failure);
        }
    }
}
