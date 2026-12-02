package rw.rebuild.agent;

import com.corrodinggames.rts.game.n;
import com.corrodinggames.rts.gameFramework.l;
import java.lang.reflect.Field;
import java.lang.reflect.Method;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * Read-only view of the built-in AI team's own task list.
 *
 * <p>The built-in AI lives in {@code com.corrodinggames.rts.game.a.a} and
 * keeps its current jobs in {@code bn} ({@code game.a.o} objects): builder
 * jobs ({@code game.a.i}) carry the building they are trying to place in
 * {@code z}, attack groups ({@code game.a.n}) carry how many units they still
 * want.  This class only reads fields and calls the unit-action name getter;
 * it never changes AI state or issues commands, so the AI keeps playing alone.
 */
final class AiIntent {
    private static final String AI_TEAM = "com.corrodinggames.rts.game.a.a";
    private static final String BUILD_TASK = "com.corrodinggames.rts.game.a.i";
    private static final String ARMY_TASK = "com.corrodinggames.rts.game.a.n";
    private static final String UNIT_ACTION = "com.corrodinggames.rts.game.units.as";

    private AiIntent() {
    }

    static Map<String, Object> dump(l engine, int teamId) throws Exception {
        if (engine == null || engine.bL == null) {
            throw new IllegalStateException("no_active_match");
        }
        n team = null;
        for (n candidate : n.d()) {
            if (candidate != null && candidate.k == teamId) {
                team = candidate;
                break;
            }
        }
        Map<String, Object> result = new LinkedHashMap<String, Object>();
        result.put("team", Integer.valueOf(teamId));
        if (team == null || !AI_TEAM.equals(team.getClass().getName())) {
            result.put("ai", Boolean.FALSE);
            result.put("json", "[]");
            return result;
        }
        result.put("ai", Boolean.TRUE);
        List<Object> rows = new ArrayList<Object>();
        Object tasks = findField(team.getClass(), "bn").get(team);
        if (tasks instanceof Iterable) {
            Class<?> buildTask = Class.forName(BUILD_TASK);
            Class<?> armyTask = Class.forName(ARMY_TASK);
            for (Object task : (Iterable<?>) tasks) {
                if (task == null) {
                    continue;
                }
                try {
                    if (buildTask.isInstance(task)) {
                        rows.add(buildRow(engine, task, buildTask));
                    } else if (armyTask.isInstance(task)) {
                        rows.add(armyRow(engine, task, armyTask));
                    }
                } catch (Throwable failure) {
                    Log.error("ai intent row failed", failure);
                }
            }
        }
        result.put("json", Json.write(rows));
        return result;
    }

    private static Map<String, Object> buildRow(l engine, Object task,
                                                Class<?> type) throws Exception {
        Map<String, Object> row = new LinkedHashMap<String, Object>();
        row.put("kind", "build");
        row.put("state", enumName(type, task, "b"));
        row.put("planned", actionName(type, task, "z"));
        row.put("secondary", actionName(type, task, "O"));
        row.put("target", point(engine, type, task));
        row.put("allowed", number(type, task, "d"));
        row.put("detail", string(type, task, "E"));
        return row;
    }

    private static Map<String, Object> armyRow(l engine, Object task,
                                               Class<?> type) throws Exception {
        Map<String, Object> row = new LinkedHashMap<String, Object>();
        row.put("kind", "army");
        row.put("wanted", integer(type, task, "l"));
        Object members = read(type, task, "F");
        row.put("units", members instanceof java.util.Collection
            ? Integer.valueOf(((java.util.Collection<?>) members).size()) : null);
        row.put("target", point(engine, type, task));
        row.put("state", integer(type, task, "b"));
        return row;
    }

    /** Task positions are world pixels; every decision uses grid cells. */
    private static List<Object> point(l engine, Class<?> type, Object task) {
        Double worldX = number(type, task, "S");
        Double worldY = number(type, task, "T");
        List<Object> point = new ArrayList<Object>();
        if (worldX == null || worldY == null) {
            point.add(null);
            point.add(null);
            return point;
        }
        point.add(Integer.valueOf(StateSnapshots.gridX(engine, worldX.floatValue())));
        point.add(Integer.valueOf(StateSnapshots.gridY(engine, worldY.floatValue())));
        return point;
    }

    private static Object enumName(Class<?> type, Object task, String name) {
        Object value = read(type, task, name);
        return value == null ? null : String.valueOf(value);
    }

    private static Object string(Class<?> type, Object task, String name) {
        Object value = read(type, task, name);
        return value == null ? null : String.valueOf(value);
    }

    private static Double number(Class<?> type, Object task, String name) {
        Object value = read(type, task, name);
        return value instanceof Number ? Double.valueOf(((Number) value).doubleValue()) : null;
    }

    private static Integer integer(Class<?> type, Object task, String name) {
        Object value = read(type, task, name);
        return value instanceof Number ? Integer.valueOf(((Number) value).intValue()) : null;
    }

    private static String actionName(Class<?> type, Object task, String name) {
        Object action = read(type, task, name);
        if (action == null) {
            return null;
        }
        try {
            Method method = Class.forName(UNIT_ACTION).getMethod("i");
            Object value = method.invoke(action);
            return value == null ? null : String.valueOf(value);
        } catch (Throwable failure) {
            return null;
        }
    }

    private static Object read(Class<?> type, Object target, String name) {
        try {
            return findField(type, name).get(target);
        } catch (Throwable failure) {
            return null;
        }
    }

    private static Field findField(Class<?> type, String name) throws Exception {
        for (Class<?> current = type; current != null; current = current.getSuperclass()) {
            try {
                Field field = current.getDeclaredField(name);
                field.setAccessible(true);
                return field;
            } catch (NoSuchFieldException missing) {
                // keep walking up
            }
        }
        throw new NoSuchFieldException(name);
    }
}
