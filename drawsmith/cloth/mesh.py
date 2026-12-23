"""입힌 천의 겉면: 세로 주름 펴기, 잘게 나누기, 옷본 자리 찾기 (ARCHITECTURE.md D-32)."""
from __future__ import annotations

import numpy as np

from drawsmith.light.engine import Points

from .figure import normals


def edges(t: np.ndarray, n: int):
    """(모서리의 두 끝, 삼각형 변마다 모서리 번호, 모서리가 쓰인 수)."""
    e = np.sort(np.stack([t, np.roll(t, -1, 1)], -1).reshape(-1, 2), 1)
    k, at, count = np.unique(e[:, 0] * n + e[:, 1], return_inverse=True, return_counts=True)
    return np.stack([k // n, k % n], -1), at.reshape(-1), count


def add(i, v, n) -> np.ndarray:
    return np.stack([np.bincount(i, v[:, c], n) for c in range(v.shape[1])], -1)


def iron(x: np.ndarray, t: np.ndarray, sheet: np.ndarray, hold: np.ndarray, wave: float, up: float = 0.25) -> np.ndarray:
    """세로로 떨어지는 주름을 편다. 천의 가로 방향으로 wave(m)보다 짧은 물결만 걸러 낸다. 세로 방향으로는 그 up배보다 짧은 것만."""
    if wave <= 0:
        return x
    n, (a, b, c) = len(x), sheet.transpose(1, 0, 2)
    d = (b - a)[:, 0] * (c - a)[:, 1] - (b - a)[:, 1] * (c - a)[:, 0]
    area = np.abs(d) / 2
    g = np.stack([np.stack([b[:, 1] - c[:, 1], c[:, 0] - b[:, 0]], -1), np.stack([c[:, 1] - a[:, 1], a[:, 0] - c[:, 0]], -1), np.stack([a[:, 1] - b[:, 1], b[:, 0] - a[:, 0]], -1)], 1) / d[:, None, None]
    k = area[:, None, None] * (g[:, :, None, 0] * g[:, None, :, 0] + up * up * g[:, :, None, 1] * g[:, None, :, 1])
    m = np.bincount(t.ravel(), np.repeat(area / 3, 3), n)
    w, lam = m * np.where(hold, 1e3, 1.0), (wave / (2 * np.pi)) ** 4
    stiff = lambda v: add(t.ravel(), np.einsum("nij,njc->nic", k, v[t]).reshape(-1, v.shape[1]), n)
    run = lambda v: w[:, None] * v + lam * stiff(stiff(v) / m[:, None])
    diag = w + lam * np.bincount(t.ravel(), (k ** 2).sum(2).ravel(), n) / m
    y, r = x.copy(), -lam * stiff(stiff(x) / m[:, None])                     # 켤레 기울기법
    z = r / diag[:, None]
    p, rz = z.copy(), (r * z).sum(0)
    first = np.sqrt(rz)
    for _ in range(600):
        q = run(p)
        a_ = rz / (p * q).sum(0)
        y, r = y + p * a_, r - q * a_
        z = r / diag[:, None]
        new = (r * z).sum(0)
        if (np.sqrt(new) < 1e-3 * first).all():
            break
        p, rz = z + p * (new / rz), new
    return y


def loop(v: np.ndarray, t: np.ndarray, keep: np.ndarray):
    """루프 세분. 가장자리는 가장자리끼리만 매끈하게 하고 keep 꼭짓점은 붙든다."""
    n = len(v)
    e, at, count = edges(t, n)
    a, b = e.T
    rim = count == 1
    s = add(at, v[np.roll(t, -2, 1).reshape(-1)], len(e))
    mid = np.where(rim[:, None], (v[a] + v[b]) / 2, 3 / 8 * (v[a] + v[b]) + s / 8)
    both = np.r_[a, b]
    deg = np.bincount(both, minlength=n)
    w = np.where(deg == 3, 3 / 16, 3 / (8 * np.maximum(deg, 1)))[:, None]
    y = v * (1 - deg[:, None] * w) + add(both, np.r_[v[b], v[a]], n) * w
    ra, rb = a[rim], b[rim]
    on = np.bincount(np.r_[ra, rb], minlength=n)
    y = np.where(((on == 2) & ~keep)[:, None], 0.75 * v + add(np.r_[ra, rb], np.r_[v[rb], v[ra]], n) / 8, np.where((on > 0)[:, None], v, y))
    return np.concatenate([y, mid]), n + at.reshape(-1, 3)


def quarter(t: np.ndarray, m: np.ndarray) -> np.ndarray:
    return np.concatenate([np.stack(c, 1) for c in ((t[:, 0], m[:, 0], m[:, 2]), (t[:, 1], m[:, 1], m[:, 0]), (t[:, 2], m[:, 2], m[:, 1]))] + [m])


def subdivide(x, t, sheet, part):
    """조각마다 따로 세분한다. 천 위의 자리도 같은 무게로 옮겨 솔기 곁의 결이 일그러지지 않는다."""
    n = len(x)
    u, first, back = np.unique((part[:, None] * n + t).ravel(), return_index=True, return_inverse=True)
    own, g = back.reshape(-1, 3), u % n
    e, at, count = edges(t, n)
    rim = np.zeros(n, bool)
    rim[e[count == 1].ravel()] = True
    share = np.bincount(g, minlength=n)
    keep = (share > 2) | ((share > 1) & rim)
    v, mu = loop(np.c_[x[g], sheet.reshape(-1, 2)[first]], own, keep[g])
    t2, u2 = quarter(t, n + at.reshape(-1, 3)), quarter(own, mu)
    out = np.zeros((n + len(e), 3))
    out[t2.ravel()] = v[u2.ravel(), :3]
    return out, t2, v[u2][..., 3:], np.tile(part, 4)


def refine(x, t, sheet, part, lines: list[np.ndarray], reach: float):
    """조각마다의 lines 둘레 reach 안에서만 삼각형을 한 번 더 나눈다. 이웃과 틈이 생기지 않는다."""
    n = len(x)
    mark = np.zeros(n, bool)
    for j, c in enumerate(lines):
        if len(c):
            m = part == j
            i, k = np.unique(t[m].ravel(), return_index=True)
            q = sheet[m].reshape(-1, 2)[k]
            mark[i[Points(np.c_[c, c[:, 0] * 0]).near(np.c_[q, q[:, 0] * 0])[0] < reach]] = True
    nn = normals(x, t)
    e, at, _ = edges(t, n)
    on = mark[e].all(1)
    new = np.full(len(e), -1)
    new[on] = n + np.arange(on.sum())
    a, b = e[on].T
    up = nn[a] + nn[b]
    up /= np.linalg.norm(up, axis=1, keepdims=True) + 1e-12
    mid = (x[a] + x[b]) / 2 + up * (np.einsum("ij,ij->i", x[b] - x[a], nn[b] - nn[a]) / 8)[:, None]
    m = new[at].reshape(-1, 3)
    half, cut = (sheet + np.roll(sheet, -1, 1)) / 2, (m >= 0).sum(1)
    out = [(t[cut == 0], sheet[cut == 0], part[cut == 0])]

    def put(sel, faces):
        v, s = np.concatenate([t[sel], m[sel]], 1), np.concatenate([sheet[sel], half[sel]], 1)
        out.extend((v[:, f], s[:, f], part[sel]) for f in faces)

    put(cut == 3, [[0, 3, 5], [1, 4, 3], [2, 5, 4], [3, 4, 5]])
    for i in range(3):
        j, k = (i + 1) % 3, (i + 2) % 3
        put((cut == 1) & (m[:, i] >= 0), [[i, 3 + i, k], [3 + i, j, k]])
        put((cut == 2) & (m[:, i] < 0), [[k, 3 + k, 3 + j], [i, j, 3 + j], [i, 3 + j, 3 + k]])
    return np.concatenate([x, mid]), *(np.concatenate([o[i] for o in out]) for i in range(3))


class Surface:
    """조각 하나의 겉면에서 옷본 자리 → 장면 자리와 방향."""

    def __init__(self, x, n, t, sheet):
        self.x, self.n, self.t, self.s = x, n, t, sheet
        c = sheet.mean(1)
        self.find = Points(np.c_[c, c[:, 0] * 0])
        a, u, v = sheet[:, 0], sheet[:, 1] - sheet[:, 0], sheet[:, 2] - sheet[:, 0]
        d = u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]
        self.a, self.inv = a, np.stack([np.stack([v[:, 1], -v[:, 0]], -1), np.stack([-u[:, 1], u[:, 0]], -1)], 1) / np.where(np.abs(d) < 1e-15, 1e-15, d)[:, None, None]

    def at(self, q: np.ndarray, slack: float = 0.35) -> tuple[np.ndarray, np.ndarray]:
        """(자리, 방향). 조각 밖이면 nan."""
        s = q.reshape(-1, 2)
        i = self.find.near(np.c_[s, s[:, 0] * 0], 12)[1]
        b = np.einsum("nkij,nkj->nki", self.inv[i], s[:, None] - self.a[i])
        w = np.concatenate([1 - b.sum(-1, keepdims=True), b], -1)
        k = w.min(-1).argmax(1)
        r = np.arange(len(s))
        w, f = w[r, k], self.t[i[r, k]]
        bad = w.min(1) < -slack
        p, n = np.einsum("ni,nij->nj", w, self.x[f]), np.einsum("ni,nij->nj", w, self.n[f])
        p[bad] = np.nan
        n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
        return p.reshape(*q.shape[:-1], 3), n.reshape(*q.shape[:-1], 3)
