"""사물 파일(`drawsmith.object/1`) → 빛 엔진의 모양 (ARCHITECTURE.md D-38).

사물마다 코드를 쓰지 않는다. 짓는 법은 몇 가지뿐이고, 무엇을 어떻게 조합해 무엇이 되는지는 파일이 정한다.

    {"format": "drawsmith.object/1", "unit": 0.01,                     파일에 적는 길이의 단위(m). 0.01이면 cm
     "rest": true,                                                     가장 낮은 곳이 바닥(높이 0)에 닿게 놓는다
     "materials": {"glaze": {"color": [0.7, 0.68, 0.62], "rough": 0.25}},
     "parts": [
       {"make": "turn", "material": "glaze", "line": [[0, 0], [3.8, 0], [3.8, 0], [4, 9]]},           옆모습 선 [축에서 떨어진 거리, 높이]를 돌린다
       {"make": "tube", "material": "glaze", "path": [[4, 0, 7], [6, 0, 5], [4, 0, 2]], "size": [[0, 1.2, 0.8]]},   길을 따라 굵어지고 가늘어지는 관
       {"make": "sheet", "material": "leaf", "path": [...], "size": [[0, 0, 0.1], [0.5, 4, 0.1], [1, 0, 0.1]], "cup": 0.4},  길을 따라 놓인 얇은 판
       {"make": "box", "material": "paper", "size": [14, 20, 3], "round": 0.2, "puff": [0, 0, 0.1]},                      모서리를 굴린 상자
       {"make": "gather", "material": "cloth", "inner": [...], "outer": [...], "out": [0, -1, 0], "folds": [1.3, 0.7, 1.5], "lift": 3, "deep": 2}]}   한 자리로 모인 천

loft는 곧은 축(z)을 따라 자른 자리의 꼴이 바뀌는 것이다(칼, 손잡이, 병목). {"make": "loft", "material": "steel", "rows": [[축에서의 자리, 반폭, 반높이, 옆으로 옮긴 거리, 위로 옮긴 거리], ...], "edge": [1, 1], "wrap": [0.85, 0.05]}.
edge = 자른 자리의 꼴 [가로, 세로]: [1, 1]은 타원, 0에 가까우면 네모, 1.25와 0.85면 능선이 선 납작한 마름모. wrap = [감은 간격, 깊이]로 가는 끈을 감은 겉.
다른 명령이 이미 지은 겉은 {"make": "net", "material": ..., "rows": [[[x, y, z], ...], ...]}로 그대로 놓는다. 손으로 적는 것이 아니다.
gather는 쥐거나 묶은 둘레(inner)에서 바깥 둘레(outer)까지 부챗살로 퍼지는 주름이다. 두 둘레는 점의 수가 같고 같은 쪽으로 돈다. out = 주름이 솟는 쪽,
folds = 주름의 수, 또는 주름마다의 폭(고르지 않아야 천처럼 보인다), lift = 가운데가 솟는 높이, deep = 주름의 깊이, sink = 바깥 끝이 밑의 천 속으로 들어가는 깊이.
flow는 바람이나 무게에 흐르는 천이다. {"make": "flow", "material": "cloth", "rows": [둘레, ...], "folds": [...], "deep": [[0, 0.4], [1, 5]]}. 큰 흐름은 rows가 정하고 주름은 그 위에 얹힌다.
rows = 위에서 아래로 내려가며 천이 지나는 가로줄(셋 안팎). 줄 하나는 점의 목록이거나 {"at": 가운데, "size": [가로 반지름, 세로 반지름], "from": 각, "to": 각, "lean": [x축, y축 기울기(도)]}인 둥근 띠다. 줄마다 점의 수는 달라도 된다. 줄은 주름의 등이 닿는 가장 바깥 자리이고(위에서 보아 시계 반대쪽으로 적을 때), 골은 거기서 안으로 팬다.
folds = 주름의 수나 주름마다의 폭, deep = 길이를 따라 바뀌는 주름의 깊이 [[자리 0~1, 깊이], ...], curl = 주름이 옆으로 말려 겹치는 정도(0~1), bend = 내려가며 주름이 옆으로 흐르는 폭(주름 하나가 1), fine = 큰 주름 사이에 드는 잔주름의 몫, gap = 겉에서 안쪽으로 띄우는 거리(안감).
hem = 폭을 따라 바뀌는 천의 길이 [[자리 0~1, 길이의 몫], ...], tips = [골의 길이, 흩어짐]이면 주름마다 길이가 다른 뾰족한 끝으로 갈라진다(해진 자락, 머리카락 다발의 끝), around = true면 주름이 가로로 감아 돈다(허리띠, 붕대).
line과 path는 점을 부드럽게 잇는다. 같은 점을 두 번 적으면 거기서 꺾인다.
size의 줄은 [길에서의 자리 0~1, 폭, 높이]다. 그 사이는 고르게 잇는다. 한 줄이면 굵기가 같다.
모두에 쓸 수 있는 것:
    at, turn       옮긴 자리와 x·y·z축으로 돌린 각(도). copies = [{"at": ..., "turn": ...}, ...]면 여러 개를 놓는다
    ribs           [개수, 깊이, 날카로움 0~1]. 둘레를 따라 도는 봉우리. 깊이는 굵기에 대한 몫
    tint           재질의 색에 곱할 색의 겹들. {"along": "length"|"around"|"x"|"y"|"z", "stops": [[0, [r, g, b]], ...], "repeat": 1, "wave": 0, "size": 1}
                   또는 {"spots": 개수, "size": [작은, 큰], "color": [r, g, b], "long": 1}. wave는 경계를 흐트러뜨리는 폭
    dent           [깊이, 크기]. 손으로 만든 것이나 자란 것의 고르지 않은 겉
    step           면 하나의 크기. 무늬가 잘면 줄인다
    nap            "length"|"around". 결이 누운 쪽. 올을 하나씩 심지 않은 겉도 paint가 이쪽으로 붓을 긋는다. 모양은 그대로다
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from .engine import LightError
from .shape import grid, unit

FORMAT = "drawsmith.object/1"
KEYS = {"format", "unit", "rest", "materials", "parts", "name", "note"}
COMMON = {"make", "material", "at", "turn", "copies", "tint", "dent", "step", "seed", "nap", "note"}
MAKES = {"turn": {"line", "ribs"}, "tube": {"path", "size", "ribs", "up"}, "sheet": {"path", "size", "cup", "up"}, "box": {"size", "round", "puff"}, "net": {"rows"}, "loft": {"rows", "edge", "wrap"},
         "gather": {"inner", "outer", "out", "folds", "lift", "deep", "sink"},
         "flow": {"rows", "folds", "deep", "curl", "bend", "fine", "gap", "hem", "tips", "around"}}
NEED = {"turn": "line", "tube": "path", "sheet": "path", "box": "size", "net": "rows", "loft": "rows", "gather": "outer", "flow": "rows"}
MOST = 1400                                  # 한 방향의 면 수
WAVES = 40                                   # 고르지 않은 무늬를 만드는 물결의 수


def smooth(points, step: float) -> np.ndarray:
    """점들을 지나는 매끈한 선. 두 번 적힌 점에서는 꺾이고, 그 점은 결과에도 두 번 들어간다."""
    p = np.asarray(points, float)
    same = np.flatnonzero(np.linalg.norm(np.diff(p, axis=0), axis=1) < 1e-9)
    out = []
    for run in np.split(p, same + 1):
        if len(run) < 2:
            out.append(run)
            continue
        q = np.concatenate([[2 * run[0] - run[1]], run, [2 * run[-1] - run[-2]]])
        k = np.r_[0, np.cumsum(np.sqrt(np.linalg.norm(np.diff(q, axis=0), axis=1)))]          # 점 사이가 고르지 않아도 고리가 지지 않는 간격
        for i in range(1, len(q) - 2):
            a, b, c, d = k[i - 1:i + 3]
            n = max(int(np.ceil(np.linalg.norm(q[i + 1] - q[i]) / step)), 4)
            t = np.linspace(b, c, n + 1)[:, None][: None if i == len(q) - 3 else -1]
            mix = lambda u, v, x, y: ((v - t) * x + (t - u) * y) / (v - u)
            one, two, three = mix(a, b, q[i - 1], q[i]), mix(b, c, q[i], q[i + 1]), mix(c, d, q[i + 1], q[i + 2])
            out.append(mix(b, c, mix(a, c, one, two), mix(b, d, two, three)))
    return np.concatenate(out)


def far(p: np.ndarray) -> np.ndarray:
    """선을 따라 간 거리, 0~1."""
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    return s / max(s[-1], 1e-12)


def stops(rows, t: np.ndarray) -> np.ndarray:
    """[자리, 값들]의 표를 t에서 읽는다. 자리 사이는 꺾임 없이 잇되 넘치지 않는다."""
    r = np.array([[x[0], *(x[1] if isinstance(x[1], list) else x[1:])] for x in rows], float)
    if len(r) == 1:
        return np.repeat(r[:, 1:], np.size(t), 0).reshape(*np.shape(t), -1)
    i = np.clip(np.searchsorted(r[:, 0], t, side="right") - 1, 0, len(r) - 2)
    w = np.maximum(np.diff(r[:, 0]), 1e-9)
    u = np.clip((t - r[i, 0]) / w[i], 0, 1)[..., None]
    d = np.diff(r[:, 1:], axis=0) / w[:, None]
    m = np.zeros_like(r[:, 1:])                                                             # 꼭대기와 바닥에서 눕는 기울기(프리치-칼슨)
    a, b = d[:-1], d[1:]
    m[1:-1] = np.where(a * b > 0, 2 * a * b / np.where(a * b > 0, a + b, 1), 0)
    m[0], m[-1] = d[0], d[-1]
    h, y = w[i][..., None], r[:, 1:]
    return (2 * u**3 - 3 * u**2 + 1) * y[i] + (u**3 - 2 * u**2 + u) * h * m[i] + (3 * u**2 - 2 * u**3) * y[i + 1] + (u**3 - u**2) * h * m[i + 1]


def rugged(p: np.ndarray, size: float, rng) -> np.ndarray:
    """어디서나 이어지는 고르지 않은 무늬. 평균 0, 흩어짐 1쯤."""
    way = unit(rng.normal(size=(WAVES, 3))) * (rng.uniform(0.5, 1.6, WAVES) * 2 * np.pi / size)[:, None]
    out = np.zeros(p.shape[:-1])
    for k, a in zip(way, rng.uniform(0, 2 * np.pi, WAVES)):
        out += np.cos(p @ k + a)
    return out / math.sqrt(WAVES / 2)


def ribs(part: dict, angle: np.ndarray) -> np.ndarray:
    """둘레의 각마다 굵기에 곱할 수."""
    if "ribs" not in part:
        return np.ones_like(angle)
    n, deep, sharp = part["ribs"]
    a = (angle * n / (2 * np.pi) + 0.5) % 1 - 0.5                                          # 봉우리에서 0
    low = np.cos(np.pi / n)
    flat = (low / np.cos((0.5 - np.abs(a)) * 2 * np.pi / n) - low) / (1 - low)               # 다각형의 변. 모서리에서 1, 변의 가운데에서 0
    return (1 - deep) + deep * ((1 - sharp) * (0.5 + 0.5 * np.cos(a * 2 * np.pi)) + sharp * flat)


def frames(p: np.ndarray, up) -> tuple[np.ndarray, np.ndarray]:
    """길의 점마다 (옆, 위). 길이 굽어도 저 혼자 꼬이지 않는다."""
    d = unit(np.gradient(p, axis=0))
    still = np.linalg.norm(np.diff(p, axis=0), axis=1) < 1e-9
    for i in np.flatnonzero(still):                                                         # 꺾인 자리는 앞뒤 토막의 쪽을 따로 따른다
        d[i], d[i + 1] = unit(p[i] - p[i - 1]) if i else d[i], unit(p[i + 2] - p[i + 1]) if i + 2 < len(p) else d[i + 1]
    u = np.array(up, float) - d[0] * (d[0] @ up)
    if np.linalg.norm(u) < 1e-3:
        u = np.cross(d[0], [1, 0, 0] if abs(d[0][0]) < 0.9 else [0, 1, 0])
    ups = [unit(u)]
    for a in d[1:]:
        ups.append(unit(ups[-1] - a * (ups[-1] @ a)))
    ups = np.array(ups)
    return np.cross(d, ups), ups


def turn(part, step):
    line = smooth(part["line"], step)
    if np.asarray(part["line"], float).shape[1] != 2 or line[:, 0].min() < -1e-6:
        raise ValueError("line은 [축에서 떨어진 거리(0 이상), 높이]의 목록입니다.")
    n = int(np.clip(2 * np.pi * line[:, 0].max() / step, 48, MOST))
    a = np.linspace(0, 2 * np.pi, n + 1)
    r = np.maximum(line[:, :1], 0) * ribs(part, a)
    return [np.stack([r * np.cos(a), r * np.sin(a), np.repeat(line[:, 1:], n + 1, 1)], -1)], [(far(line), a / (2 * np.pi))]


def tube(part, step):
    p = smooth(part["path"], step)
    t = far(p)
    size = np.maximum(stops(part.get("size", [[0, 1, 1]]), t), 0) / 2
    n = int(np.clip(2 * np.pi * size.max() / step, 24, MOST))
    a = np.linspace(0, 2 * np.pi, n + 1)
    side, up = frames(p, part.get("up", [0, 0, 1]))
    r = ribs(part, a - np.pi / 2)[None, :, None]
    ring = p[:, None] + r * (size[:, :1, None] * np.cos(a)[None, :, None] * side[:, None] + size[:, 1:, None] * np.sin(a)[None, :, None] * up[:, None])
    ends = [np.repeat(p[i][None, None], n + 1, 1) for i in (0, -1)]                          # 막힌 끝. 끝의 굵기가 0이면 넓이가 없어 사라진다
    return [np.concatenate([ends[0], ring[:1], ring, ring[-1:], ends[1]])], [(np.r_[0, 0, t, 1, 1], a / (2 * np.pi))]


def sheet(part, step):
    p = smooth(part["path"], step)
    t = far(p)
    size = np.maximum(stops(part.get("size", [[0, 1, 0.1]]), t), 0) / 2
    side, up = frames(p, part.get("up", [0, 0, 1]))
    n = int(np.clip(2 * size[:, 0].max() / step, 8, MOST))
    x = np.linspace(-1, 1, n + 1)
    lift = part.get("cup", 0) * x**2 * size[:, :1]
    across = p[:, None] + (x * size[:, :1])[..., None] * side[:, None] + lift[..., None] * up[:, None]
    thick = size[:, 1:, None] * up[:, None]
    top, low = across + thick, (across - thick)[:, ::-1]
    loop = np.concatenate([top, top[:, -1:], low[:, :1], low, low[:, -1:], top[:, :1]], 1)     # 두 번 적은 모서리에서 꺾인다
    mid = p[:, None] + 0 * loop
    u = (np.r_[x, 1, 1, x[::-1], -1, -1] + 1) / 2
    return [np.concatenate([mid[:1], loop[:1], loop, loop[-1:], mid[-1:]])], [(np.r_[0, 0, t, 1, 1], u)]


def box(part, step):
    half = np.array(part["size"], float) / 2
    if half.shape != (3,) or half.min() <= 0:
        raise ValueError("size는 [가로, 깊이, 높이]입니다.")
    r, puff = min(part.get("round", 0), half.min() * 0.999), np.array(part.get("puff", [0, 0, 0]), float)

    def marks(h):
        n = int(np.clip(2 * (h - r) / step, 2, MOST))
        arc = np.tan(np.linspace(0, np.pi / 4, 8)) if r > 0 else np.zeros(1)
        return np.concatenate([-(h - r) - r * arc[:0:-1], np.linspace(-(h - r), h - r, n + 1), (h - r) + r * arc[1:]])

    out, where = [], []
    for k in range(3):
        i, j = (k + 1) % 3, (k + 2) % 3
        a, b = marks(half[i]), marks(half[j])
        for s in (-1, 1):
            q = np.zeros((len(a), len(b), 3))
            q[..., i], q[..., j], q[..., k] = a[:, None], b, s * half[k]
            if r > 0:
                c = np.clip(q, r - half, half - r)
                q = c + r * unit(q - c)
            for m in range(3):
                n1, n2 = (m + 1) % 3, (m + 2) % 3
                q[..., m] += np.sign(q[..., m]) * puff[m] * (1 - (q[..., n1] / half[n1])**2) * (1 - (q[..., n2] / half[n2])**2) * (np.abs(q[..., m]) / half[m])
            out.append(q)
            where.append(((a / half[i] + 1) / 2, (b / half[j] + 1) / 2))
    return out, where


def net(part, step):
    p = np.asarray(part["rows"], float)
    if p.ndim != 3 or p.shape[2] != 3 or min(p.shape[:2]) < 2:
        raise ValueError("rows는 [x, y, z]가 가로세로로 늘어선 표입니다.")
    return [p], [(far(p[:, p.shape[1] // 2]), far(p[p.shape[0] // 2]))]


def loft(part, step):
    rows = np.asarray(part["rows"], float)
    if rows.ndim != 2 or not 3 <= rows.shape[1] <= 5 or len(rows) < 2 or rows[:, 1:3].min() < 0:
        raise ValueError("rows는 [자리, 반폭, 반높이, 옆, 위]의 목록입니다. 반폭과 반높이는 0 이상입니다.")
    line = smooth(np.pad(rows, ((0, 0), (0, 5 - rows.shape[1]))), step)
    half = np.maximum(line[:, 1:3], 0)
    a = np.linspace(0, 2 * np.pi, int(np.clip(2 * np.pi * half.max() / step, 48, MOST)) + 1)
    wide, high = part.get("edge", [1, 1])
    x, y = (np.sign(c) * np.abs(c)**e for c, e in ((np.cos(a).round(12), wide), (np.sin(a).round(12), high)))
    more = np.zeros((len(line), 1))
    if "wrap" in part:                                                                      # 비스듬히 감은 끈. 끈 사이는 좁게 팬다
        gap, deep = part["wrap"]
        more = deep * (np.abs(np.sin(np.pi * line[:, :1] / gap + a / 2))**0.55 - 0.6)
    p = np.stack([line[:, 3:4] + (half[:, :1] + more) * x, line[:, 4:] + (half[:, 1:] + more) * y, np.repeat(line[:, :1], len(a), 1)], -1)
    ends = [np.repeat(p[i].mean(0)[None, None], len(a), 1) for i in (0, -1)]
    return [np.concatenate([ends[0], p[:1], p, p[-1:], ends[1]])], [(np.r_[0, 0, far(line), 1, 1], a / (2 * np.pi))]


def gather(part, step):
    inner, outer, out = (np.asarray(part[k], float) for k in ("inner", "outer", "out"))
    if inner.shape != outer.shape or inner.ndim != 2 or inner.shape[1] != 3 or len(inner) < 3 or out.shape != (3,):
        raise ValueError("inner와 outer는 점의 수가 같은 [x, y, z]의 목록이고, out은 [x, y, z]입니다.")
    size = np.linalg.norm(np.diff(outer, axis=0), axis=1).sum()
    n = int(np.clip(size / step, 60, MOST))
    s, k, room = np.linspace(0, 1, n + 1), np.linspace(0, 1, len(inner)), np.hanning(2 * (n // 14) + 3)
    pad = len(room) // 2

    def loop(q):
        q = np.stack([np.interp(s, k, q[:, i]) for i in range(3)], 1)
        q = np.concatenate([2 * q[:1] - q[pad:0:-1], q, 2 * q[-1:] - q[-2:-pad - 2:-1]])
        return np.stack([np.convolve(q[:, i], room / room.sum(), "valid") for i in range(3)], 1)

    a, b, out = loop(inner), loop(outer), unit(out)
    wide = np.asarray(part.get("folds", 8), float)
    wide = np.ones(int(wide)) if wide.ndim == 0 else wide
    edge = np.r_[0, np.cumsum(wide)] / wide.sum()
    at = np.interp(s, edge, np.arange(len(edge)))
    rng = np.random.default_rng(part.get("seed", 0))
    tall = np.interp(s, (edge[1:] + edge[:-1]) / 2, rng.uniform(0.6, 1.2, len(wide)))
    ridge = np.abs(np.sin(np.pi * at))**0.75                                                # 등은 둥글고 골은 좁다
    lift, deep, sink = part.get("lift", size / 12), part.get("deep", size / 20), part.get("sink", size / 12)
    long = np.linspace(0, 1, int(np.clip(np.linalg.norm(b - a, axis=1).max() / step, 40, MOST)) + 1)
    rows, phase = [], rng.uniform(0, 6)
    for t in long:
        up = np.sin(np.pi * min(t * 1.05, 1))**0.8
        bent = np.interp(s + 0.03 * np.sin(3 * t + 9 * s + phase) * t, s, ridge)              # 주름은 곧지 않고 조금씩 휜다
        fade = (1 - 0.95 * t**1.6) * (0.92 + 0.2 * np.sin(5 * s + phase + t))                  # 바깥으로 가며 풀린다
        small = 0.15 * np.sin(2.3 * np.pi * at + 4 * t + phase)
        high = lift * up - sink * t**4 + deep * ((0.2 + 0.8 * up * tall) * bent * fade + small * up)
        rows.append(a + (b - a) * t + out * high[:, None])
    return [np.array(rows)], [(long, s)]


def across(row, n: int) -> np.ndarray:
    """가로줄 하나를 고른 간격의 점 n개로."""
    if isinstance(row, dict):
        if lost := sorted(set(row) - {"at", "size", "from", "to", "lean"}):
            raise ValueError(f"둥근 띠에 쓸 수 없는 항목: {', '.join(lost)}")
        a = np.radians(np.linspace(row.get("from", 0), row.get("to", 360), 721))
        x, y = np.cos(a) * row["size"][0], np.sin(a) * row["size"][1]
        lean = np.tan(np.radians(row.get("lean", [0, 0])))
        q = np.array(row["at"], float) + np.stack([x, y, x * lean[0] + y * lean[1]], 1)
    else:
        q = np.asarray(row, float)
        q = smooth(q, np.linalg.norm(np.diff(q, axis=0), axis=1).sum() / 720)
    t = far(q)
    return np.stack([np.interp(np.linspace(0, 1, n), t, q[:, i]) for i in range(3)], 1)


def flow(part, step):
    if len(part["rows"]) < 2:
        raise ValueError("rows는 둘 이상의 가로줄입니다.")
    coarse = np.stack([across(r, 121) for r in part["rows"]])
    wide = max(np.linalg.norm(np.diff(r, axis=0), axis=1).sum() for r in coarse)
    high = np.linalg.norm(np.diff(coarse, axis=0), axis=2).sum(0).max()
    n, m = int(np.clip(wide / step, 80, MOST)), int(np.clip(high / step, 40, MOST))
    lines = np.stack([across(r, n + 1) for r in part["rows"]])
    k = np.r_[0, np.cumsum(np.linalg.norm(np.diff(lines, axis=0), axis=2).mean(1))]
    k /= k[-1]
    t, s = np.linspace(0, 1, m + 1), np.linspace(0, 1, n + 1)
    slope = np.gradient(lines, k, axis=0) if len(k) > 2 else np.repeat((lines[1:] - lines[:1]) / (k[1] - k[0]), 2, 0)
    i = np.clip(np.searchsorted(k, t, "right") - 1, 0, len(k) - 2)
    h = (k[i + 1] - k[i])[:, None, None]
    u = ((t - k[i]) / (k[i + 1] - k[i]))[:, None, None]
    base = (2 * u**3 - 3 * u**2 + 1) * lines[i] + (u**3 - 2 * u**2 + u) * h * slope[i] + (3 * u**2 - 2 * u**3) * lines[i + 1] + (u**3 - u**2) * h * slope[i + 1]
    if part.get("around"):                                                                    # 주름이 가로로 감아 돈다
        base, t, s = np.ascontiguousarray(base.transpose(1, 0, 2)[:, ::-1]), s, t
        n, m, wide = m, n, high
    loop = np.abs(base[:, 0] - base[:, -1]).max() < 1e-6 * wide
    along, side = np.gradient(base, axis=0), np.gradient(base, axis=1)
    if loop:
        side[:, 0] = side[:, -1] = (base[:, 1] - base[:, -2]) / 2
    size = np.linalg.norm(side, axis=2, keepdims=True) * n                                   # 이 높이에서 천의 폭
    side, out = unit(side), unit(np.cross(side, along))
    share = np.asarray(part.get("folds", 8), float)
    share = np.ones(int(share)) if share.ndim == 0 else share
    edge, rng = np.r_[0, np.cumsum(share)] / share.sum(), np.random.default_rng(part.get("seed", 0))
    many = len(share)
    drift = part.get("bend", 0) * (t**1.3 + 0.12 * np.sin(2.6 * np.pi * t + rng.uniform(0, 6)))[:, None] / many
    where = s[None] + drift
    turnp = where % 1 if loop else np.clip(where, -0.2, 1.2)
    phase = np.interp(turnp, edge, np.arange(many + 1.0))
    if not loop:                                                                             # 옆으로 흘러 나간 자리도 같은 폭으로 잇는다
        phase = np.where(where > 1, many + (where - 1) * many, np.where(where < 0, where * many, phase))
    each = np.mod(phase, many)

    def own(low, high):                                                                      # 주름마다 다른 값. 골에서 이웃과 이어진다
        q = rng.uniform(low, high, many)
        return np.interp(each, np.r_[-0.5, np.arange(many) + 0.5, many + 0.5], np.r_[q[-1], q, q[0]])

    t2 = t[:, None]
    lift = own(0.55, 1.25)
    born, gone = own(-0.35, 0.3), own(0.75, 1.9)                                              # 어떤 주름은 늦게 생기고 어떤 주름은 먼저 풀린다
    alive = np.clip((t2 - born) / 0.35, 0, 1)**2 * (3 - 2 * np.clip((t2 - born) / 0.35, 0, 1)) * (1 - 0.6 * np.clip((t2 - gone) / 0.4, 0, 1))
    lift = lift * (0.3 + 0.7 * alive)
    deep = stops(part.get("deep", [[0, wide / 60], [1, wide / 25]]), np.repeat(t, n + 1)).reshape(phase.shape)
    lean = own(-0.55, 0.55)                                                                  # 한쪽은 완만하고 한쪽은 가파르다
    a = 2 * np.pi * phase
    a = a + lean * np.sin(a)
    wave = (0.5 - 0.5 * np.cos(a))**0.85                                                     # 등은 겉에 닿고 골은 안으로 팬다
    fine = part.get("fine", 0.25)
    small = np.sin(2 * a + 5 * t2 + lift * 9) * np.clip(t2 * 1.6 - 0.3, 0, 1) + 0.5 * np.sin(3 * a - 7 * t2 + 4 * lean) * np.clip(np.sin(3 * np.pi * t2 + 5 * lean), 0, 1)
    height = deep * lift * (wave + 0.35 * fine * small) - part.get("gap", 0)
    fold = size[..., 0] / many
    slide = part.get("curl", 0) * np.minimum(deep * 0.55, fold * 0.32) * np.sin(a) * lift
    p = base + out * height[..., None] + side * slide[..., None]
    reach = stops(part["hem"], s).ravel() if "hem" in part else np.ones(n + 1)
    if tips := part.get("tips"):                                                              # 주름마다 길이가 다른 뾰족한 끝
        low, spread, end = tips[0], tips[1], phase[-1]
        peak = np.interp(np.mod(end, many), np.arange(many) + 0.5, rng.uniform(1 - spread, 1, many), period=many)
        reach = reach * (low + (peak - low) * (1 - np.abs(2 * np.mod(end, 1) - 1)**1.2))
    if "hem" in part or tips:
        at = np.clip(t[:, None] * reach[None], 0, 1) * m
        i = np.minimum(at.astype(int), m - 1)
        f, j = (at - i)[..., None], np.arange(n + 1)[None]
        p = p[i, j] * (1 - f) + p[i + 1, j] * f
    if loop:
        p[:, -1] = p[:, 0]
    return [p], [(t, s)]


def facing(p: np.ndarray) -> np.ndarray:
    """늘어선 점마다 면의 방향. 겹쳐 적힌 점은 저마다 제 쪽 면만 따르고, 한 바퀴 돌아 만나는 자리는 하나로 잇는다."""
    q = grid(*p.shape[:2])
    v = p.reshape(-1, 3)
    n = np.zeros_like(v)
    for t in (q[:, :3], q[:, [0, 2, 3]]):
        c = np.repeat(np.cross(v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]]), 3, 0)
        n += np.stack([np.bincount(t.ravel(), c[:, k], len(v)) for k in range(3)], -1)
    n = n.reshape(p.shape)
    if np.abs(p[:, 0] - p[:, -1]).max() < 1e-9:
        n[:, 0] = n[:, -1] = n[:, 0] + n[:, -1]
    for row in (0, -1):                                                                     # 한 점으로 모인 끝
        if np.ptp(p[row], axis=0).max() < 1e-9:
            n[row] = n[row].sum(0)
    return unit(n)


def spotted(layer: dict, p: np.ndarray, rng) -> np.ndarray:
    """겉에 흩어진 점들이 덮은 몫."""
    flat, (low, high) = p.reshape(-1, 3), layer.get("size", [0.1, 0.3])
    on = np.zeros(len(flat))
    axis = np.eye(3)[np.ptp(flat, axis=0).argmax()]                                         # 길쭉한 점은 긴 쪽으로 눕는다
    for c in flat[rng.integers(0, len(flat), int(layer["spots"]))]:
        r = (low + (high - low) * rng.random()**2) / 2
        near = np.flatnonzero(np.abs(flat - c).max(1) < r * 1.3 * max(layer.get("long", 1), 1))
        d = flat[near] - c
        d = d - np.outer(d @ axis, axis) * (1 - 1 / layer.get("long", 1))
        on[near] = np.maximum(on[near], np.clip((1.25 - np.linalg.norm(d, axis=1) / r) / 0.5, 0, 1))
    return on.reshape(p.shape[:-1])


def tinted(part: dict, p: np.ndarray, t: np.ndarray, u: np.ndarray, rng, box) -> np.ndarray:
    color = np.ones(p.shape)
    for layer in part.get("tint", []):
        if "spots" in layer:
            on = spotted(layer, p, rng)[..., None]
            color *= 1 - on + on * np.array(layer.get("color", [0.3, 0.2, 0.1]), float)
            continue
        along = layer.get("along", "length")
        if along in ("x", "y", "z"):
            k = "xyz".index(along)
            x = (p[..., k] - box[0][k]) / max(box[1][k] - box[0][k], 1e-9)
        else:
            x = np.broadcast_to(t[:, None] if along == "length" else u, p.shape[:2])
        if layer.get("wave"):
            x = x + layer["wave"] * rugged(p, layer.get("size", 1), rng)
        x = x * layer.get("repeat", 1)
        color *= stops(layer["stops"], x % 1 if layer.get("repeat", 1) != 1 else np.clip(x, 0, 1))
    return color


def spin(deg) -> np.ndarray:
    (cx, cy, cz), (sx, sy, sz) = np.cos(np.radians(deg)), np.sin(np.radians(deg))
    return np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]]) @ np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]]) @ np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])


def unspin(r: np.ndarray) -> list:
    """spin의 거꾸로: 회전에서 x·y·z축으로 돌린 각."""
    y = np.arcsin(np.clip(-r[2, 0], -1, 1))
    if abs(r[2, 0]) > 1 - 1e-9:
        return np.degrees([np.arctan2(-r[1, 2], r[1, 1]), y, 0]).tolist()
    return np.degrees([np.arctan2(r[2, 1], r[2, 2]), y, np.arctan2(r[1, 0], r[0, 0])]).tolist()


def placed(d: dict, r: np.ndarray, at: np.ndarray, unit_: float) -> list:
    """사물 파일의 부분들을 r로 돌려 at에 놓은 부분들. 길이의 단위는 unit_인 파일에 넣을 것으로 바꾸지 않고 다르면 물린다."""
    if d.get("unit", 0.01) != unit_:
        raise LightError(f"unit이 {unit_:g}이어야 함께 놓을 수 있습니다.", "unit")
    out = []
    for part in d["parts"]:
        if "copies" in part:                                                                # 여러 개는 저마다의 자리에서 함께 돈다
            for c in part["copies"]:
                s = spin(c.get("turn", [0, 0, 0]))
                one = {**{k: v for k, v in part.items() if k != "copies"}, "turn": unspin(s @ spin(part.get("turn", [0, 0, 0]))), "at": (s @ np.array(part.get("at", [0, 0, 0]), float) + c.get("at", [0, 0, 0])).tolist()}
                out += placed({"unit": unit_, "parts": [one]}, r, at, unit_)
            continue
        out.append({**part, "turn": np.round(unspin(r @ spin(part.get("turn", [0, 0, 0]))), 6).tolist(), "at": np.round(r @ np.array(part.get("at", [0, 0, 0]), float) + at, 5).tolist()})
    return out


def built(part: dict, unit_: float, where: str) -> np.ndarray:
    """부분 하나 → 삼각형마다 (자리 9, 방향 9, 색 9). 단위 m."""
    make = part.get("make")
    if make not in MAKES:
        raise LightError(f"make는 {', '.join(MAKES)} 가운데 하나여야 합니다.", where)
    if lost := sorted(set(part) - COMMON - MAKES[make]):
        raise LightError(f"{make}에 쓸 수 없는 항목: {', '.join(lost)}", where)
    for k in (NEED[make], "material"):
        if k not in part:
            raise LightError("필요한 항목이 없습니다.", f"{where}.{k}")
    rng = np.random.default_rng(part.get("seed", 0))
    try:
        rows = np.stack([across(r, 61) for r in part["rows"]]) if make == "flow" else np.asarray(part["size"] if make == "box" else part[NEED[make]], float)
        big = rows.max() if make == "box" else np.ptp(rows.reshape(-1, 3), axis=0).max() if make in ("net", "flow") else np.ptp(rows[:, 0]) if make == "loft" else np.linalg.norm(np.diff(rows, axis=0), axis=1).sum()
        sides, places = globals()[make](part, part.get("step", big / 260))
        everything = np.concatenate([p.reshape(-1, 3) for p in sides])
        bounds, out = (everything.min(0), everything.max(0)), []
        look = rng.bit_generator.state
        for p, (t, u) in zip(sides, places):
            rng.bit_generator.state = look                                                  # 상자의 여섯 면에 같은 무늬가 이어진다
            color, n, q = tinted(part, p, t, u, rng, bounds), facing(p), grid(*p.shape[:2])
            tri = np.concatenate([q[:, :3], q[:, [0, 2, 3]]])
            a, b, c = (p.reshape(-1, 3)[tri] - everything.mean(0)).transpose(1, 0, 2)
            if (a * np.cross(b, c)).sum() < 0:                                              # 방향은 늘 바깥을 본다
                n, tri = -n, tri[:, ::-1]
            if "dent" in part:
                deep, wide = part["dent"]
                p = p + n * (deep * rugged(p, wide, np.random.default_rng(part.get("seed", 0) + 1)))[..., None]
                m = facing(p)
                n = np.where((m * n).sum(-1, keepdims=True) < 0, -m, m)
            f = [x.reshape(-1, 3)[tri] for x in (p, n, color)]
            if nap := part.get("nap"):
                side = {"length": 0, "around": 1}[nap]
                lie, late = np.gradient(p, axis=side), np.broadcast_to(t[:, None] if side == 0 else u, p.shape[:2])
                f.append(np.stack([p, lie, np.repeat(late[..., None], 3, -1)], -2).reshape(-1, 3, 3)[tri[:, 0]])
            full = np.linalg.norm(np.cross(f[0][:, 1] - f[0][:, 0], f[0][:, 2] - f[0][:, 0]), axis=1) > 1e-12 * big**2
            out.append(np.stack([x[full] for x in f], 1))
    except (TypeError, ValueError, IndexError, KeyError) as exc:
        raise LightError(f"{make}을(를) 지을 수 없습니다: {exc}", where) from None
    f, whole = np.concatenate(out), []
    r, at = spin(part.get("turn", [0, 0, 0])), np.array(part.get("at", [0, 0, 0]), float)
    for c in part.get("copies", [{}]):
        s, to = spin(c.get("turn", [0, 0, 0])), np.array(c.get("at", [0, 0, 0]), float)
        put = [((f[:, 0] @ r.T + at) @ s.T + to) * unit_, f[:, 1] @ r.T @ s.T, f[:, 2]]
        if f.shape[1] > 3:                                                                  # 결: (자리, 누운 쪽, 뿌리에서 떨어진 정도)
            put.append(np.stack([((f[:, 3, 0] @ r.T + at) @ s.T + to) * unit_, f[:, 3, 1] @ r.T @ s.T, f[:, 3, 2]], 1))
        whole.append(np.stack(put, 1))
    f = np.concatenate(whole)
    return f.reshape(len(f), -1)


def check(d, where: str) -> dict:
    if not isinstance(d, dict) or d.get("format") != FORMAT:
        raise LightError(f"format은 {FORMAT!r}이어야 합니다.", where)
    if lost := sorted(set(d) - KEYS):
        raise LightError(f"모르는 항목: {', '.join(lost)}", where)
    if not isinstance(d.get("parts"), list) or not d["parts"]:
        raise LightError("parts가 비어 있습니다.", where)
    return d


def shapes(d: dict, where: str, naps: dict | None = None) -> dict:
    """사물 파일의 내용 → {재질: (삼각형, 면 값, 꼭짓점 방향과 색)}. naps를 주면 결이 적힌 부분의 {재질: 삼각형마다 (자리 3, 누운 쪽 3, 뿌리에서 떨어진 정도)}를 담는다(없는 삼각형은 NaN)."""
    groups, lies = {}, {}
    for i, part in enumerate(d["parts"]):
        f = built(part, d.get("unit", 0.01), f"{where}.parts[{i}]")
        groups.setdefault(part["material"], []).append(f[:, :27])
        lies.setdefault(part["material"], []).append(f[:, 27:34] if "nap" in part else np.full((len(f), 7), np.nan))
    if naps is not None:
        naps.update({m: np.concatenate(v) for m, v in lies.items() if any(np.isfinite(k).any() for k in v)})
    out, low = {}, min(f[:, 2:9:3].min() for fs in groups.values() for f in fs) if d.get("rest") else 0
    for m, fs in groups.items():
        f = np.concatenate(fs)
        f[:, 2:9:3] -= low
        out[m] = f[:, :9].reshape(-1, 3, 3), np.zeros((len(f), 4)), f[:, 9:]
    return out


def read(path: Path) -> dict:
    try:
        return check(json.loads(path.read_text(encoding="utf-8")), path.name)
    except FileNotFoundError:
        raise LightError("파일이 없습니다.", str(path)) from None
    except json.JSONDecodeError as exc:
        raise LightError(f"JSON이 아닙니다: {exc}", str(path)) from None
