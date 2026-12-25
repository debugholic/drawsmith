"""입힌 옷을 자세가 바뀐 몸으로 살과 함께 옮긴다 (ARCHITECTURE.md D-32)."""
from __future__ import annotations

import numpy as np

from drawsmith.light.engine import Points

from .figure import Figure, normals
from .garment import GarmentError

NEAR, SOFT, THIN = 24, 0.013, 3      # 함께 옮길 살의 수, 가까운 살에 쏠리는 것을 무르게 하는 거리(m), 살의 점을 몇에 하나 쓸지


def frames(v: np.ndarray, t: np.ndarray, to: np.ndarray) -> np.ndarray:
    """점마다 그 둘레의 살이 돈 정도(회전 3x3). 겉의 방향과 이웃한 점 하나가 있는 쪽으로 잰다."""
    peer = np.arange(len(v))
    peer[t.ravel()] = np.roll(t, -1, 1).ravel()

    def axes(x):
        n = normals(x, t)
        e = x[peer] - x
        e -= n * (e * n).sum(1, keepdims=True)
        e /= np.maximum(np.linalg.norm(e, axis=1, keepdims=True), 1e-12)
        return np.stack([n, e, np.cross(n, e)], -1)

    r = axes(to) @ axes(v).transpose(0, 2, 1)
    r[np.abs(np.linalg.det(r) - 1) > 0.01] = np.eye(3)
    return r


class Carry:
    """was와 now = 점이 하나씩 짝이 맞는 같은 몸의 두 자세."""

    def __init__(self, was: Figure, now: Figure):
        v, to, r = [], [], []
        for k, (a, t) in was.parts.items():
            b = now.parts.get(k, (np.empty((0, 3)),))[0]
            if a.shape != b.shape:
                raise GarmentError("--was의 몸과 --on의 몸은 점이 하나씩 짝이 맞아야 합니다.", k)
            used = np.unique(t)[::THIN if len(t) > 20000 else 1]
            v, to, r = [*v, a[used]], [*to, b[used]], [*r, frames(a, t, b)[used]]
        self.v, self.to, self.r = (np.concatenate(x) for x in (v, to, r))
        self.near = Points(self.v)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        out = np.empty_like(x, "f8")
        for s in (slice(i, i + 200000) for i in range(0, len(x), 200000)):
            p = x[s].astype(float)
            d, i = self.near.near(p, min(NEAR, len(self.v)))
            w = 1 / (d + SOFT) ** 2
            w /= w.sum(1, keepdims=True)
            mid, to = (np.einsum("nk,nki->ni", w, q[i]) for q in (self.v, self.to))
            u, _, h = np.linalg.svd(np.einsum("nk,nkij->nij", w, self.r[i]))         # 섞은 회전은 조금 줄어드니 다시 온전한 회전으로 만든다
            out[s] = np.einsum("nij,nj->ni", u @ h, p - mid) + to
        return out

    def whole(self, z) -> dict:
        """입힌 옷 파일의 겉면, 실, 부속을 통째로 옮긴다. 천 셈은 다시 하지 않는다."""
        names = z.files if hasattr(z, "files") else list(z)
        out = {k: z[k] for k in names}
        out["drape_x"] = self(z["drape_x"]).astype("f4")
        for k in names:
            if k.startswith("tri:"):
                r = "round:" + k[4:]
                p, same = np.unique(z[k].reshape(-1, 3), axis=0, return_inverse=True)
                same = same.ravel()
                out[k] = self(p)[same].astype("f4").reshape(z[k].shape)
                out[r] = z[r].copy()
                out[r][:, :9] = spun(z[k].reshape(-1, 3, 3), out[k].reshape(-1, 3, 3), z[r][:, :9].reshape(-1, 3, 3)).reshape(-1, 9)
            elif k.startswith("ends:"):
                e = z[k].copy()
                e[:, :3], e[:, 3:6] = self(e[:, :3]), self(e[:, 3:6])
                out[k] = e
        return out


def spun(a: np.ndarray, b: np.ndarray, way: np.ndarray) -> np.ndarray:
    """삼각형이 a에서 b로 돈 만큼 꼭짓점의 방향을 돌린다."""
    def axes(x):
        e = x[:, 1] - x[:, 0]
        e = e / np.maximum(np.linalg.norm(e, axis=1, keepdims=True), 1e-12)
        n = np.cross(e, x[:, 2] - x[:, 0])
        n = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
        return np.stack([e, n, np.cross(e, n)], -1)

    return (way @ (axes(b.astype(float)) @ axes(a.astype(float)).transpose(0, 2, 1)).transpose(0, 2, 1)).astype("f4")
