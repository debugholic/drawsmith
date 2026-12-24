"""견줄 것: 사진에서 잰 선·점과 모델의 윤곽·점 줄을 짝짓는다 (ARCHITECTURE.md D-33)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import line, raster
from .files import PhotoError, known
from .model import Model, State

JUMP = 0.02
"""앞뒤가 모델 크기의 이만큼 벌어지면 안쪽 윤곽으로 본다."""

NEAR = 12.0
"""열린 선에서 모델 윤곽을 거꾸로 견줄 때 살피는 거리(px)."""


@dataclass
class Pairs:
    """모델의 자리(점 셋의 섞음)와 가야 할 사진의 자리. way는 재는 방향, share는 몫(합이 1), gap은 방향의 다름까지 친 거리."""
    ids: np.ndarray
    mix: np.ndarray
    goal: np.ndarray
    way: np.ndarray
    share: np.ndarray
    far: np.ndarray
    gap: np.ndarray


class Target:
    """on: `outline`은 바깥 윤곽(양쪽으로 견줌), `edge`는 안쪽까지 모든 윤곽, 번호 줄은 모델 위의 선, points는 이름마다 점 하나."""

    def __init__(self, name: str, d: dict, model: Model, sight: dict, limit: float):
        where = f"targets.{name}"
        known(d, {"line", "on", "of", "points", "limit", "weight"}, where)
        self.name, self.m = name, model
        self.limit, self.weight = float(d.get("limit", limit)), float(d.get("weight", 1))
        self.of, self.points, self.trail = d.get("of"), None, None
        if "points" in d:
            miss = [k for k in d["points"] if k not in sight["points"]]
            if miss:
                raise PhotoError(f"잰 파일에 없는 점입니다: {', '.join(miss)}", where)
            self.points = np.array(list(d["points"].values()), int)
            self.goal, self.guess = np.array([sight["points"][k] for k in d["points"]], float), False
            self._inside(self.points, where)
            return
        if d.get("line") not in sight["lines"]:
            raise PhotoError(f"잰 파일에 없는 선입니다: {d.get('line')}", where)
        s = sight["lines"][d["line"]]
        self.goal, self.sure, self.closed, self.guess = np.array(s["points"], float), np.array(s["sure"], float), s["closed"], s.get("guess", False)
        self.normal, self.on = line.normal(self.goal, self.closed), d.get("on", "edge")
        self.out = line.outward(self.goal, self.closed, s.get("inside"))
        if isinstance(self.on, list):
            self.trail = np.array(self.on, int)
            self._inside(self.trail, where)
            if len(self.trail) < 2:
                raise PhotoError("on의 번호 줄은 둘 이상이어야 합니다.", where)
        elif self.on not in ("outline", "edge"):
            raise PhotoError("on은 outline, edge, 점 번호 줄 가운데 하나입니다.", where)
        self.faces = None if self.of is None else model.weight(self.of, where)[model.faces].mean(1) > 0.5

    def _inside(self, ids: np.ndarray, where: str) -> None:
        if ids.min() < 0 or ids.max() >= len(self.m.points):
            raise PhotoError("모델에 없는 점 번호입니다.", where)

    def edge(self, s: State, p: np.ndarray, size: int, room: float) -> tuple[np.ndarray, ...]:
        """지금 모델의 윤곽 자리, 그 자리를 이루는 점 셋과 섞는 몫, 빈 쪽을 보는 화소 방향."""
        lo, hi = self.goal.min(0) - room, self.goal.max(0) + room
        k = min(size / (hi - lo).max(), 4.0)
        w, h = (int(np.ceil(v * k)) + 1 for v in hi - lo)
        q = np.c_[(p[:, :2] - lo) * k, p[:, 2]]
        depth, face = raster.cover(q, self.m.faces, w, h, self.faces if self.on == "outline" else None)
        at, look, f, void = raster.edges(depth, face, JUMP * self.m.span)
        keep = ((at > 0) & (at < [w - 1, h - 1])).all(1)
        if self.on == "outline":
            keep &= void
        elif self.faces is not None:
            keep &= self.faces[f]
        at, tri = at[keep], self.m.faces[f[keep]]
        a, b, c = (q[tri[:, i], :2] for i in range(3))
        area = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])
        area = np.where(np.abs(area) < 1e-9, 1e-9, area)
        u = ((at[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (at[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])) / area
        v = ((b[:, 0] - a[:, 0]) * (at[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (at[:, 0] - a[:, 0])) / area
        mix = np.clip(np.stack([1 - u - v, u, v], 1), 0, 1)
        return at / k + lo, tri, mix / mix.sum(1, keepdims=True), look[keep]

    def pairs(self, s: State, p: np.ndarray, size: int = 700, room: float = 25.0, lean: float = 0.0) -> Pairs | None:
        """lean > 0이면 방향이 다른 윤곽을 그만큼(px) 멀리 본다. 물체 쪽을 아는 선은 반대로 선 윤곽도 멀리 본다."""
        if self.points is not None:
            n = len(self.points)
            ids, mix = np.repeat(self.points, 2)[:, None].repeat(3, 1), np.tile([1.0, 0, 0], (2 * n, 1))
            goal, way = np.repeat(self.goal, 2, 0), np.tile(np.eye(2), (n, 1))
            far = np.repeat(np.linalg.norm(p[self.points, :2] - self.goal, axis=1), 2) / np.sqrt(2)
            return Pairs(ids, mix, goal, way, np.full(2 * n, 1 / n), far, far)
        if self.trail is not None:
            a, b = self.trail[:-1], self.trail[1:]
            t = np.linspace(0, 1, 6)[:-1] + 0.1
            tri = np.stack([np.repeat(a, 5), np.repeat(b, 5), np.repeat(a, 5)], 1)
            mix = np.stack([np.tile(1 - t, len(a)), np.tile(t, len(a)), np.zeros(5 * len(a))], 1)
            at, look = (p[tri, :2] * mix[..., None]).sum(1), None
        else:
            at, tri, mix, look = self.edge(s, p, size, room)
            if len(at) < 3:
                return None
        g, e = self.goal, at
        if lean:
            m = self._across(at)
            if look is not None and self.out is not None:
                m *= np.where((m * look).sum(1) < 0, -1, 1)[:, None]
                g, e = np.c_[g, self.out * lean], np.c_[e, m * lean]
            else:
                twice = lambda n: np.stack([n[:, 0] ** 2 - n[:, 1] ** 2, 2 * n[:, 0] * n[:, 1]], 1) * lean / 2
                g, e = np.c_[g, twice(self.normal)], np.c_[e, twice(m)]
        j, gap = line.nearest(g, e)
        far = np.linalg.norm(self.goal - at[j], axis=1)
        share = self.sure / max(self.sure.sum(), 1e-9)
        if self.on == "edge":
            return Pairs(tri[j], mix[j], self.goal, self.normal, share, far, gap)
        some = np.arange(len(at)) if len(at) < 500 else np.linspace(0, len(at) - 1, 500).astype(int)
        i, over = line.nearest(e[some], g)
        # 열린 선은 재지 않은 곳이 둘레에 있다. 끝 너머와 멀리 떨어진 모델 윤곽은 다른 곳의 것으로 본다
        inner = np.ones(len(i), bool) if self.closed else (i > 0) & (i < len(self.goal) - 1) & (np.linalg.norm(self.goal[i] - at[some], axis=1) < NEAR)
        some, i, over = some[inner], i[inner], over[inner]
        back = self.sure[i] / max(self.sure[i].sum(), 1e-9)
        return Pairs(np.r_[tri[j], tri[some]], np.r_[mix[j], mix[some]], np.r_[self.goal, self.goal[i]], np.r_[self.normal, self.normal[i]],
                     np.r_[share, back] / (2 if len(some) else 1), np.r_[far, np.linalg.norm(self.goal[i] - at[some], axis=1)], np.r_[gap, over])

    @staticmethod
    def _across(at: np.ndarray) -> np.ndarray:
        """윤곽 자리마다 둘레 자리들이 늘어선 방향에 수직인 방향."""
        n, k = np.empty_like(at), min(12, len(at))
        for i in range(0, len(at), 512):
            d = ((at[i:i + 512, None] - at[None]) ** 2).sum(-1)
            q = at[np.argpartition(d, k - 1, axis=1)[:, :k]]
            q = q - q.mean(1, keepdims=True)
            n[i:i + 512] = np.linalg.eigh(np.einsum("nki,nkj->nij", q, q))[1][:, :, 0]
        return n
