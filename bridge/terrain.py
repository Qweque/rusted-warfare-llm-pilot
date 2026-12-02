"""Rusted Warfare 地图地面可达性与寻路（纯标准库）。

rows[y][x] 是单字符地形；"." 与 "=" 可行走，其余字符（含未知）按不可通行处理。
坐标 x 向右、y 向下；斜向移动不允许同时穿过两个不可通行格夹出的拐角。
"""

from collections import OrderedDict, deque

WALKABLE = frozenset({".", "="})

__all__ = [
    "WALKABLE",
    "valid_grid",
    "walkable_at",
    "ground_path",
    "ground_reachable",
    "next_waypoint",
    "nearest_walkable",
]

_DIRS8 = (
    (-1, -1), (0, -1), (1, -1),
    (-1, 0), (1, 0),
    (-1, 1), (0, 1), (1, 1),
)
_SNAP_RADIUS = 6
_DEFAULT_MAX_NODES = 200000
_CACHE_MAX = 96
_CACHE = OrderedDict()
_MISS = object()


def _is_int(value):
    return isinstance(value, int) and not isinstance(value, bool)


def _as_point(point):
    if not isinstance(point, (list, tuple)) or len(point) != 2:
        return None
    x, y = point
    if not _is_int(x) or not _is_int(y):
        return None
    return (x, y)


def _normalize_rows(rows):
    if not isinstance(rows, (list, tuple)) or not rows:
        return None
    width = None
    normalized = []
    for row in rows:
        if not isinstance(row, str):
            return None
        if width is None:
            width = len(row)
            if width == 0:
                return None
        elif len(row) != width:
            return None
        normalized.append(row)
    return tuple(normalized)


def _cache_get(key):
    value = _CACHE.get(key, _MISS)
    if value is _MISS:
        return _MISS
    _CACHE.move_to_end(key)
    return value


def _cache_put(key, value):
    _CACHE[key] = value
    _CACHE.move_to_end(key)
    while len(_CACHE) > _CACHE_MAX:
        _CACHE.popitem(last=False)


def valid_grid(rows, width, height) -> bool:
    """rows 能构成 width x height 的字符网格时返回 True。"""
    if not isinstance(rows, (list, tuple)):
        return False
    if not _is_int(width) or not _is_int(height) or width < 0 or height < 0:
        return False
    if len(rows) != height:
        return False
    for row in rows:
        if not isinstance(row, str) or len(row) != width:
            return False
    return True


def walkable_at(rows, x, y) -> bool:
    """该格地面单位可通行（越界或输入非法返回 False）。"""
    if not isinstance(rows, (list, tuple)) or not _is_int(x) or not _is_int(y):
        return False
    if y < 0 or y >= len(rows):
        return False
    row = rows[y]
    if not isinstance(row, str) or x < 0 or x >= len(row):
        return False
    return row[x] in WALKABLE


def nearest_walkable(rows, x, y, *, max_radius=6):
    """切比雪夫半径 max_radius 内最近的可行走格。

    平手先比曼哈顿距离，再取 y、x 更小者；没有则返回 None。
    """
    if not _is_int(x) or not _is_int(y) or not _is_int(max_radius) or max_radius < 0:
        return None
    best = None
    best_key = None
    for dy in range(-max_radius, max_radius + 1):
        for dx in range(-max_radius, max_radius + 1):
            nx = x + dx
            ny = y + dy
            if not walkable_at(rows, nx, ny):
                continue
            key = (max(abs(dx), abs(dy)), abs(dx) + abs(dy), ny, nx)
            if best_key is None or key < best_key:
                best_key = key
                best = (nx, ny)
    return best


def _snap_start_goal(rows_t, start, goal):
    """终点优先吸附，再吸附起点；半径内都找不到可行走格则返回 None。"""
    gx, gy = goal
    if not walkable_at(rows_t, gx, gy):
        goal = nearest_walkable(rows_t, gx, gy, max_radius=_SNAP_RADIUS)
        if goal is None:
            return None
    sx, sy = start
    if not walkable_at(rows_t, sx, sy):
        start = nearest_walkable(rows_t, sx, sy, max_radius=_SNAP_RADIUS)
        if start is None:
            return None
    return start, goal


def _bfs_path(rows_t, start, goal, max_nodes):
    width = len(rows_t[0])
    height = len(rows_t)
    sx, sy = start
    gx, gy = goal
    start_index = sy * width + sx
    goal_index = gy * width + gx
    if start_index == goal_index:
        return (start,)

    parent = [-1] * (width * height)
    parent[start_index] = start_index
    queue = deque([start_index])
    expanded = 0
    found = False

    while queue:
        current = queue.popleft()
        expanded += 1
        if expanded > max_nodes:
            return None
        if current == goal_index:
            found = True
            break
        cx = current % width
        cy = current // width
        for dx, dy in _DIRS8:
            nx = cx + dx
            ny = cy + dy
            if nx < 0 or nx >= width or ny < 0 or ny >= height:
                continue
            if rows_t[ny][nx] not in WALKABLE:
                continue
            if dx and dy:
                # 两个正交邻格都不可通行时禁止斜穿拐角
                if (rows_t[cy][nx] not in WALKABLE
                        and rows_t[ny][cx] not in WALKABLE):
                    continue
            nxt = ny * width + nx
            if parent[nxt] != -1:
                continue
            parent[nxt] = current
            queue.append(nxt)

    if not found:
        return None

    path = []
    node = goal_index
    while node != start_index:
        path.append((node % width, node // width))
        node = parent[node]
    path.append(start)
    path.reverse()
    return tuple(path)


def _get_path(rows_t, start, goal, max_nodes):
    use_cache = max_nodes == _DEFAULT_MAX_NODES
    key = (rows_t, start, goal, None)
    if use_cache:
        cached = _cache_get(key)
        if cached is not _MISS:
            return cached

    resolved = _snap_start_goal(rows_t, start, goal)
    if resolved is None:
        path = None
    else:
        path = _bfs_path(rows_t, resolved[0], resolved[1], max_nodes)

    if use_cache:
        _cache_put(key, path)
    return path


def ground_path(rows, start, goal, *, max_nodes=200000):
    """8 方向 BFS 最短地面路径，返回含起点和终点的 [(x,y),...]。

    端点不可行走时先在半径 6 内吸附；起点==终点返回单格路径；
    不可达或输入非法返回 None；max_nodes 限制扩展格数，超限视为不可达。
    """
    rows_t = _normalize_rows(rows)
    if rows_t is None:
        return None
    s = _as_point(start)
    g = _as_point(goal)
    if s is None or g is None:
        return None
    if not _is_int(max_nodes) or max_nodes < 0:
        return None
    path = _get_path(rows_t, s, g, max_nodes)
    return None if path is None else list(path)


def ground_reachable(rows, start, goal) -> bool:
    """地面路径存在则为 True；端点不可行走时先在半径 6 内吸附，失败返回 False。"""
    rows_t = _normalize_rows(rows)
    if rows_t is None:
        return False
    s = _as_point(start)
    g = _as_point(goal)
    if s is None or g is None:
        return False
    return _get_path(rows_t, s, g, _DEFAULT_MAX_NODES) is not None


def next_waypoint(rows, start, goal, *, lookahead=8):
    """沿地面路径向前约 lookahead 步的格子。

    路径长度 <= lookahead+1 时返回路径终点（吸附后的 goal）；
    不可达或输入非法返回 None；起点==终点返回吸附后的起点。
    """
    rows_t = _normalize_rows(rows)
    if rows_t is None:
        return None
    s = _as_point(start)
    g = _as_point(goal)
    if s is None or g is None or not _is_int(lookahead):
        return None
    if lookahead < 0:
        lookahead = 0

    key = (rows_t, s, g, lookahead)
    cached = _cache_get(key)
    if cached is not _MISS:
        return cached

    path = _get_path(rows_t, s, g, _DEFAULT_MAX_NODES)
    if path is None:
        waypoint = None
    elif len(path) <= lookahead + 1:
        waypoint = path[-1]
    else:
        waypoint = path[lookahead]

    _cache_put(key, waypoint)
    return waypoint
