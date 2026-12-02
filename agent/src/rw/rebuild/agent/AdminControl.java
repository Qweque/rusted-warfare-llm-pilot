package rw.rebuild.agent;

import java.io.File;
import java.io.FileOutputStream;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.util.concurrent.ConcurrentLinkedQueue;

/**
 * Local file based control channel for the AI takeover feature.
 *
 * <p>The scripts under {@code tools/} write one line into
 * {@code ai-mode.request}. This poller moves the request onto a queue that the
 * game thread drains, and writes the result into {@code ai-mode.status}.
 * It deliberately does not use the NDJSON port because that port has a single
 * writer and is normally occupied by the pilot bridge.
 */
final class AdminControl {
    private static final long POLL_MS = 400L;

    private final File requestFile;
    private final File statusFile;
    private final ConcurrentLinkedQueue<String> requests = new ConcurrentLinkedQueue<String>();
    private volatile boolean running;

    AdminControl(String directory) {
        File dir = new File(directory);
        this.requestFile = new File(dir, "ai-mode.request");
        this.statusFile = new File(dir, "ai-mode.status");
    }

    void start() {
        File parent = this.requestFile.getParentFile();
        if (parent != null && !parent.isDirectory()) {
            parent.mkdirs();
        }
        this.running = true;
        Thread thread = new Thread(new Runnable() {
            @Override
            public void run() {
                pollLoop();
            }
        }, "rw-ai-admin");
        thread.setDaemon(true);
        thread.start();
    }

    String poll() {
        return this.requests.poll();
    }

    void status(String line) {
        String text = line + System.lineSeparator();
        synchronized (this) {
            FileOutputStream output = null;
            try {
                output = new FileOutputStream(this.statusFile, false);
                output.write(text.getBytes(StandardCharsets.UTF_8));
                output.flush();
            } catch (IOException failure) {
                Log.error("admin status write failed", failure);
            } finally {
                if (output != null) {
                    try {
                        output.close();
                    } catch (IOException ignored) {
                    }
                }
            }
        }
    }

    private void pollLoop() {
        while (this.running) {
            try {
                if (this.requestFile.isFile()) {
                    byte[] bytes = Files.readAllBytes(this.requestFile.toPath());
                    if (this.requestFile.delete()) {
                        String text = new String(bytes, StandardCharsets.UTF_8).trim();
                        if (!text.isEmpty()) {
                            status("AI_TAKEOVER command=pending request=" + oneLine(text));
                            this.requests.offer(text);
                        }
                    }
                }
            } catch (Throwable failure) {
                Log.error("admin request poll failed", failure);
            }
            try {
                Thread.sleep(POLL_MS);
            } catch (InterruptedException interrupted) {
                Thread.currentThread().interrupt();
                return;
            }
        }
    }

    private static String oneLine(String text) {
        return text.replace('\r', ' ').replace('\n', ' ').trim();
    }
}
