"""입힌 옷 파일(`drawsmith.worn/1`)을 손질하려고 펼친 것: 천의 그물, 조각, 겉면의 자리 (ARCHITECTURE.md D-45)."""
from __future__ import annotations

import json

import numpy as np

from drawsmith.light.engine import Points

from .carry import Carry
from .figure import normals
from .garment import GarmentError
from .mesh import add, edges


def table(rows, at) -> np.ndarray:
    """[[자리, 값], …]을 자리에서 읽는다. 자리의 차례는 묻지 않는다."""
    r = np.array(sorted(rows), float)
    return np.interp(at, r[:, 0], r[:, 1])


class Worn:
    """arrays = 파일의 배열. x, t = 천의 꼭짓점과 삼각형, sheet = 삼각형 꼭짓점마다 옷본 자리, part = 삼각형마다 조각 번호."""

    def __init__(self, z):
        self.arrays = {k: z[k] for k in (z.files if hasattr(z, "files") else z)}
        self.materials = json.loads(str(self.arrays["materials"]))
        self.tops = []                                                       # 앞트임 띠의 위 끝. 목둘레 띠가 그 앞 끝까지 이어진다
        self.laid = []                                                       # 얹은 띠의 (겉면의 점, 방향). 다음 띠는 그 위에 얹힌다
        if "sewn" not in self.arrays:                                        # 옷본 없이 지은 신발이나 벨트. 색만 고칠 수 있다
            self.panels, self.edges = [], {}
            return
        self.x, self.t = self.arrays["drape_x"].astype(float), self.arrays["drape_t"].astype(np.int64)
        self.sheet, self.part = self.arrays["drape_s"].astype(float), self.arrays["drape_p"].astype(int)
        sewn = json.loads(str(self.arrays["sewn"]))
        self.panels, self.edges = sewn["panels"], {k: np.array(v) for k, v in sewn["edges"].items()}

    @property
    def normals(self) -> np.ndarray:
        return normals(self.x, self.t)

    def panel(self, name: str) -> list[int]:
        """이름의 조각과 그 거울 짝."""
        found = [i for i, p in enumerate(self.panels) if p.rstrip("~") == name]
        if not found:
            raise GarmentError(f"없는 조각입니다: {name!r}", "panel")
        return found

    def neighbours(self):
        """꼭짓점의 값을 이웃과 고르는 함수."""
        e, _, _ = edges(self.t, len(self.x))
        both, back, deg = np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]], np.maximum(np.bincount(e.ravel(), minlength=len(self.x)), 1)[:, None]
        return lambda v: add(both, v[back], len(self.x)) / deg

    def swell(self) -> np.ndarray:
        """꼭짓점마다 접힌 등은 +, 골은 - (m). 잔 떨림과 몸의 큰 굽음은 빼고 접힘만 남긴다."""
        mean, a = self.neighbours(), self.x
        size = float(np.median(np.linalg.norm(a[self.t[:, 0]] - a[self.t[:, 1]], axis=1)))
        for _ in range(3):
            a = (a + mean(a)) / 2
        b = a
        for _ in range(int(np.clip(round(14 * (.008 / size) ** 2), 2, 60))):     # 그물이 성겨도 같은 넓이에서 고른다
            b = (b + mean(b)) / 2
        return ((a - b) * self.normals).sum(1)

    def reshape(self, to: np.ndarray) -> None:
        """천의 꼭짓점을 to로 옮기고, 겉면과 실과 부속을 함께 데려간다."""
        self.arrays = Follow(self.x, to).whole(self.arrays)
        self.x = to

    def at(self, j: int, q) -> np.ndarray:
        """옷본 자리 q가 입은 옷에서 놓인 자리. 조각 밖이면 가장 가까운 삼각형에서 잇댄다."""
        q = np.atleast_2d(np.asarray(q, float))
        m = np.flatnonzero(self.part == j)
        s = self.sheet[m]
        flip = -1 if np.median(s[..., 0]) < 0 and np.median(q[:, 0]) > 0 else 1
        q = q * [flip, 1]
        _, near = Points(np.c_[s.mean(1), np.zeros(len(m))]).near(np.c_[q, np.zeros(len(q))], min(12, len(m)))
        out = np.zeros((len(q), 3))
        for k, p in enumerate(q):
            a, u, v = s[near[k], 0], s[near[k], 1] - s[near[k], 0], s[near[k], 2] - s[near[k], 0]
            det, r = u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0], p - a
            b, c = (r[:, 0] * v[:, 1] - r[:, 1] * v[:, 0]) / det, (u[:, 0] * r[:, 1] - u[:, 1] * r[:, 0]) / det
            i = np.argmax(np.minimum(np.minimum(b, c), 1 - b - c))
            t = self.x[self.t[m[near[k][i]]]]
            out[k] = t[0] + b[i] * (t[1] - t[0]) + c[i] * (t[2] - t[0])
        return out

    def span(self, j: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """조각 j의 (높이, 안쪽 끝, 바깥쪽 끝). 1 cm마다 잰다."""
        s = self.sheet[self.part == j].reshape(-1, 2)
        row, low = np.floor(s[:, 1] / .01).astype(int), np.floor(s[:, 1].min() / .01).astype(int)
        n = row.max() - low + 1
        a, b = np.full(n, np.inf), np.full(n, -np.inf)
        np.minimum.at(a, row - low, s[:, 0])
        np.maximum.at(b, row - low, s[:, 0])
        ok = np.isfinite(a)
        return ((np.arange(n) + low + .5) * .01)[ok], a[ok], b[ok]

    def corners(self, material: str = "fabric") -> dict:
        """겉면 삼각형의 꼭짓점마다 {point 자리, panel 조각 번호, sheet 옷본의 가로 자리, height 옷본의 높이, across 조각의 안쪽 0 ~ 바깥쪽 1, inner·outer 안쪽과 바깥쪽 끝까지의 거리}."""
        if "tri:" + material not in self.arrays:
            raise GarmentError(f"없는 재질입니다: {material!r}", "material")
        p, q = self.arrays["tri:" + material].astype(float), self.arrays["round:" + material][:, 9:].reshape(-1, 3, 3)[..., :2] - [2.0, 1.0]
        d, i = Points(self.x[self.t].mean(1)).near(p.mean(1), 8)                    # 솔기 곁에서는 옷본 자리까지 맞는 조각을 고른다
        off = np.linalg.norm(np.abs(self.sheet.mean(1))[i] - np.abs(q.mean(1))[:, None], axis=2)
        part = self.part[np.take_along_axis(i, (d + off).argmin(1)[:, None], 1)[:, 0]]
        across, sheet, beside = np.zeros(q.shape[:2]), q[..., 0].copy(), np.full((2, *q.shape[:2]), np.inf)
        for j in range(len(self.panels)):
            m = part == j
            if not m.any() or not (self.part == j).any():
                continue
            y, a, b = self.span(j)
            lo, hi = (np.interp(q[m][..., 1], y, v) for v in (a, b))
            sheet[m] *= -1 if self.panels[j].endswith("~") else 1
            beside[:, m] = sheet[m] - lo, hi - sheet[m]
            across[m] = np.clip((sheet[m] - lo) / np.maximum(hi - lo, 1e-6), 0, 1)
        return {"point": p, "panel": part, "sheet": sheet, "height": q[..., 1], "across": across, "inner": beside[0], "outer": beside[1]}


class Follow(Carry):
    """성긴 천이 옮겨 간 만큼 그 둘레의 겉면을 옮긴다."""
    COUNT, SOFT = 8, .0025

    def __init__(self, was: np.ndarray, now: np.ndarray):
        self.shift, self.near = now - was, Points(was)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        d, i = self.near.near(x, self.COUNT)
        w = (np.clip(1 - (d / (d[:, -1:] + 1e-9)) ** 2, 0, 1) + 1e-6) / (d + self.SOFT) ** 2          # 끝의 몫이 0으로 스러져야 이웃이 바뀌는 자리에 층이 안 생긴다
        return x + np.einsum("nk,nki->ni", w / w.sum(1, keepdims=True), self.shift[i])
