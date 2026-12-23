"""모양 만들기와 면 다루기: 상자, 땅, 네모 면 둥글리기, 면 방향, 경계 따라 자르기."""
from __future__ import annotations

import numpy as np

CORNERS = np.array([(x, y, z) for z in (-1, 1) for y in (-1, 1) for x in (-1, 1)]) / 2
SIDES = np.array([(0, 2, 3, 1), (4, 5, 7, 6), (0, 1, 5, 4), (2, 6, 7, 3), (0, 4, 6, 2), (1, 3, 7, 5)])


def boxes(items) -> np.ndarray:
    """상자들의 삼각형(n, 3, 3). items = [(가운데 x, y, z, 크기 x, y, z)], 단위 m."""
    b = np.asarray(items, float).reshape(-1, 6)
    q = (b[:, None, :3] + CORNERS[None] * b[:, None, 3:])[:, SIDES].reshape(-1, 4, 3)
    return np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]]])


def ground(x0, x1, y0, y1) -> np.ndarray:
    g = np.array([(x0, y0, 0), (x1, y0, 0), (x1, y1, 0), (x0, y1, 0)], float)
    return g[[[0, 1, 2], [0, 2, 3]]]


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


def quads(faces) -> np.ndarray:
    """면 목록 → 네모 번호표. 세모는 마지막 번호를 되풀이하고, 모서리가 다섯 이상이면 첫 꼭짓점에서 나눈다."""
    out = []
    for f in faces:
        if len(f) == 4:
            out.append(f)
        else:
            out += [(f[0], f[i], f[i + 1], f[i + 1]) for i in range(1, len(f) - 1)]
    return np.array(out, int).reshape(-1, 4)


def smoother(q, p):
    """네모 면을 넷으로 나누며 둥글린다(캣멀-클라크). 세모는 마지막 번호가 되풀이된 네모.

    p의 칸은 자리 말고도 얼마든지 붙일 수 있고 함께 이어진다. 처음 꼭짓점은 번호가 그대로 남는다."""
    n, m, tri = len(p), len(q), q[:, 3] == q[:, 2]
    center = np.where(tri[:, None], p[q[:, :3]].mean(1), p[q].mean(1))
    e = np.sort(np.stack([q, np.roll(q, -1, 1)], -1).reshape(-1, 2), 1).astype(np.int64)
    key, at, count = np.unique(e[:, 0] * n + e[:, 1], return_inverse=True, return_counts=True)
    ends = np.stack([key // n, key % n], 1)
    point = ends[:, 0] == ends[:, 1]
    rim = (count == 1) & ~point
    face = np.repeat(np.arange(m), 4)
    use = ~(np.repeat(tri, 4) & (np.tile(np.arange(4), m) == 3))

    def gather(size, where, what):
        return np.stack([np.bincount(where, what[:, k], size) for k in range(what.shape[1])], -1)

    mid = p[ends].mean(1)
    edge = np.where((rim | point)[:, None], mid, (2 * mid + gather(len(ends), at, center[face])) / 4)
    valence = np.bincount(ends[~point].ravel(), minlength=n)
    around = gather(n, q.ravel()[use], center[face][use]) / np.maximum(np.bincount(q.ravel()[use], minlength=n), 1)[:, None]
    middle = (gather(n, ends[~point, 0], mid[~point]) + gather(n, ends[~point, 1], mid[~point])) / np.maximum(valence, 1)[:, None]
    k = np.maximum(valence, 3)[:, None]
    moved = (around + 2 * middle + (k - 3) * p) / k
    border = gather(n, ends[rim, 0], mid[rim]) + gather(n, ends[rim, 1], mid[rim])
    on_rim = np.bincount(ends[rim].ravel(), minlength=n) > 0
    moved = np.where(on_rim[:, None], p * 0.5 + border * 0.25, moved)
    moved = np.where(valence[:, None] > 0, moved, p)         # 되풀이된 모서리가 남긴, 어느 면에도 안 쓰는 꼭짓점
    ei, ff = n + at.reshape(m, 4), n + len(ends) + np.arange(m)
    out = np.stack([q, ei, np.repeat(ff[:, None], 4, 1), np.roll(ei, 1, 1)], -1)
    out[tri, 2, 1] = ei[tri, 3]                              # 세모의 셋째 꼭짓점은 되풀이된 모서리를 건너 첫 꼭짓점 쪽 모서리와 잇는다
    return out.reshape(-1, 4)[use], np.concatenate([moved, edge, center])


def normals(q, p):
    n = np.cross(p[q[:, 2]] - p[q[:, 0]], p[q[:, 3]] - p[q[:, 1]])
    return unit(np.stack([np.bincount(q.ravel(), np.repeat(n[:, k], 4), len(p)) for k in range(3)], -1))


def spread(q, w, times: int):
    """꼭짓점 값을 이웃과 고르게 섞는다. 뼈 경계의 톱니를 무디게 할 때 쓴다."""
    e = np.stack([q, np.roll(q, -1, 1)], -1).reshape(-1, 2)
    e = np.unique(np.sort(e[e[:, 0] != e[:, 1]], 1), axis=0)
    many = np.maximum(np.bincount(e.ravel(), minlength=len(w)), 1)
    for _ in range(times):
        w = (w + (np.bincount(e[:, 0], w[e[:, 1]], len(w)) + np.bincount(e[:, 1], w[e[:, 0]], len(w))) / many) / 2
    return w


def cut(corners, w):
    """w = 0.5인 선을 따라 삼각형을 잘라 (안쪽, 바깥쪽)으로 나눈다. corners = (n, 3, 값들), w = (n, 3)."""
    into, out = w >= 0.5, []
    count = into.sum(1)
    for side in (True, False):
        whole = corners[count == (3 if side else 0)]
        parts = [whole]
        for odd in (True, False):                       # 혼자 다른 쪽에 있는 꼭짓점을 맨 앞에 둔다
            on = np.where(count == (1 if odd else 2))[0]
            first = (into[on] == odd).argmax(1)
            turn = (first[:, None] + [0, 1, 2]) % 3
            c, v = corners[on[:, None], turn], w[on[:, None], turn]
            t = ((0.5 - v[:, :1]) / (v[:, 1:] - v[:, :1]))[..., None]
            m = c[:, :1] + (c[:, 1:] - c[:, :1]) * t
            if odd == side:
                parts.append(np.stack([c[:, 0], m[:, 0], m[:, 1]], 1))
            else:
                parts += [np.stack([m[:, 0], c[:, 1], c[:, 2]], 1), np.stack([m[:, 0], c[:, 2], m[:, 1]], 1)]
        out.append(np.concatenate(parts))
    return out


def grid(rows: int, cols: int) -> np.ndarray:
    """가로세로로 늘어선 점들을 잇는 네모 번호표."""
    i = np.arange(rows * cols).reshape(rows, cols)
    return np.stack([i[:-1, :-1], i[:-1, 1:], i[1:, 1:], i[1:, :-1]], -1).reshape(-1, 4)


class Model:
    """재질 이름마다 네모 면을 모은다. 마지막에 triangles()로 한꺼번에 꺼낸다."""

    def __init__(self):
        self.parts: dict[str, list] = {}

    def add(self, material: str, points, faces, value=0.0, lamp=(0.0, 0.0), side: float = 0.0) -> None:
        """value = 면마다 유리의 비침 또는 잎의 밝기, lamp = 방 불의 (켜지는 때, 전구색), side = 건물 옆면이면 1."""
        q = np.asarray(points, float).reshape(-1, 3)[np.asarray(faces).reshape(-1, 4)]
        v = np.zeros((len(q), 4))
        v[:, 0], v[:, 1:3], v[:, 3] = value, lamp, side
        self.parts.setdefault(material, []).append((q, v))

    def boxes(self, material: str, items) -> None:
        """items = [(가운데 x, y, z, 크기 x, y, z)]"""
        b = np.asarray(items, float).reshape(-1, 6)
        self.add(material, b[:, None, :3] + CORNERS[None] * b[:, None, 3:], SIDES[None] + 8 * np.arange(len(b))[:, None, None])

    def tubes(self, material: str, items, sides: int = 8) -> None:
        """둥근 막대. items = [(시작점, 끝점, 반지름)]. 끝은 뚫려 있다."""
        a, b, r = (np.array([i[k] for i in items], float) for k in range(3))
        d = (b - a) / np.linalg.norm(b - a, axis=1, keepdims=True)
        u = unit(np.cross(d, np.where(np.abs(d[:, 2:]) > 0.9, [[1.0, 0, 0]], [[0, 0, 1.0]])))
        angle = np.arange(sides) * 2 * np.pi / sides
        ring = (u[:, None] * np.cos(angle)[None, :, None] + np.cross(d, u)[:, None] * np.sin(angle)[None, :, None]) * r[:, None, None]
        k = np.arange(sides)
        next_ = (k + 1) % sides
        faces = np.stack([k, next_, next_ + sides, k + sides], -1)[None] + 2 * sides * np.arange(len(a))[:, None, None]
        self.add(material, np.concatenate([a[:, None] + ring, b[:, None] + ring], 1), faces)

    def triangles(self) -> dict:
        """재질마다 (삼각형 n×3×3, 면 값 n×4, None). body.build()의 면과 같은 꼴."""
        out = {}
        for m, parts in self.parts.items():
            q, v = (np.concatenate([p[k] for p in parts]) for k in (0, 1))
            t = np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]]])
            full = np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1) > 1e-12
            out[m] = t[full], np.concatenate([v, v])[full], None
        return out
