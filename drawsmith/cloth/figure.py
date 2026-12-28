"""옷을 입을 몸: 읽기, 선 자세, 거리장, 옷본을 두를 첫 자리 (ARCHITECTURE.md D-32)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from drawsmith.light.body import turned
from drawsmith.light.engine import Points

from . import line
from .garment import GarmentError
from .pattern import Panel, Sewn

CELL = 0.005                 # 거리장 한 칸(m)
LAYER = 0.005                # 먼저 입은 옷의 두께(m)
BEND = 0.06                  # 꺾인 관절에서 천이 도는 길이(m)


def normals(v: np.ndarray, t: np.ndarray) -> np.ndarray:
    n = np.cross(v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]])
    out = np.stack([np.bincount(t.ravel(), np.repeat(n[:, i], 3), len(v)) for i in range(3)], -1)
    return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-12)


def beside(v: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """점마다 선분 ab까지의 거리."""
    t = np.clip((v - a) @ (b - a) / ((b - a) @ (b - a)), 0, 1)
    return np.linalg.norm(v - a - t[:, None] * (b - a), axis=1)


class Figure:
    def __init__(self, path, rig: dict):
        """몸 파일: 정점과 면을 담은 JSON(`drawsmith.mesh/1`)이거나, 같은 이름의 npz를 가리키는 JSON. rig = 두르기 파일(garment.py)."""
        path, self.rig, unit = Path(path), rig, rig["unit"]
        try:
            d = json.loads(path.read_text(encoding="utf-8"))
            if "vertices" in d:
                parts = {"body": (np.array(d["vertices"], float), np.array(d["faces"], int))}
            else:
                z = np.load(path.with_suffix(".npz"))
                parts = {k[:-2]: (z[k].astype(float), z[k[:-2] + "_T"].astype(int)) for k in z.files if k.endswith("_V")}
        except FileNotFoundError as exc:
            raise GarmentError("몸 파일이 없습니다.", str(exc.filename)) from None
        except (json.JSONDecodeError, KeyError, ValueError):
            raise GarmentError("몸 파일이 아닙니다.", str(path)) from None
        if not parts:
            raise GarmentError("몸 파일에 정점이 없습니다.", str(path))
        self.parts = {k: (turned(v) * unit, t) for k, (v, t) in parts.items()}
        self.joints = {k: turned(np.array(v, float)) * unit for k, v in d.get("joints", {}).items()}
        self.fork = None
        self.under: list[tuple[np.ndarray, np.ndarray]] = []       # 먼저 입은 옷 (꼭짓점, 면)

    def joint(self, name: str) -> np.ndarray:
        if name not in self.joints:
            raise GarmentError(f"몸 파일의 joints에 {name}이 있어야 합니다.", "joints")
        return self.joints[name]

    def lifted(self) -> dict:
        """늘어뜨린 것(두르기 파일의 tube)의 마지막 마디를 걷어 낸 몸. 바지를 입을 때 허리 곁의 손이 천을 받치지 않게 손을 든 셈으로 둔다."""
        r = self.rig["tube"]
        limbs = [[self.joint(k) for k in names] for names in (r["joints"], r.get("other", [k.replace("left", "right") for k in r["joints"]]))]
        out = {}
        for k, (v, t) in self.parts.items():
            gone, n = np.zeros(len(v), bool), normals(v, t)
            for q in limbs:
                way = (q[-1] - q[-2]) / np.linalg.norm(q[-1] - q[-2])
                past = ((v - q[-2]) @ way > 0.03) & (beside(v, q[-2], q[-1]) < beside(v, q[-3], q[-2]))     # 깊이 굽힌 팔에서는 오금의 살을 타고 윗마디로 번진다
                far = np.linalg.norm(v - q[-1], axis=1)
                on = past & (((v - q[-1]) * n).sum(1) > 0)                                    # 관절은 제 살의 안에 있다. 손이 닿은 허리의 살은 관절 쪽을 본다
                on &= far < max(0.03, far[on].min(initial=1) * 1.2)
                on &= far < 0.1                                                              # 끝 관절의 살에서 이어진 데까지 번져 간다
                while True:
                    more = on.copy()
                    more[t[on[t].any(1)]] = True
                    more &= past
                    if (more == on).all():
                        break
                    on = more
                gone |= on
            t = t[~gone[t].any(1)]
            used, i = np.unique(t, return_inverse=True)
            out[k] = (v[used], i.reshape(-1, 3))
        return out

    # ---------- 갈래의 자세
    def stance(self, d: dict) -> None:
        """천이 낄 틈만큼 갈래를 벌리고, 마지막에 설 자세를 정한다. 몸의 모양은 그대로다."""
        r = self.rig["fork"]
        root, bend = self.joint(r["joints"][0]), self.joint(r["joints"][1]).copy()
        if d.get("even"):
            self.even(root)
            bend[0] = np.mean([abs(self.joint(k)[0]) for k in (r["joints"][1], r["joints"][1].replace("left", "right"))])
        top, tilt = root[2] + r["root_band"][1], d.get("open", 0.03)
        for k, (v, t) in self.parts.items():
            on = (np.abs(v[:, 0]) < root[0] + r["reach"][0]) & (v[:, 2] < top)
            v = v.copy()
            v[:, 0] += np.where(on, np.sign(v[:, 0]) * np.clip(top - v[:, 2], 0, None) * tilt, 0)
            self.parts[k] = (v, t)
        bend[0] += (top - bend[2]) * tilt
        self.fork = {"root": float(root[2]), "root_x": float(root[0]), "bend_x": float(bend[0]), "bend_z": float(bend[2]),
                     "lift": np.radians(d.get("lift", [0, 0])), "rest": np.radians(d.get("rest", [[0, 0], [0, 0]])), "root_band": r["root_band"], "bend_band": r["bend_band"], "seat": r["seat"]}

    def even(self, root: np.ndarray) -> None:
        """한쪽으로 쏠려 선 두 갈래를 가운데로 되돌린다. 높이마다 통째로 옮기므로 굵기와 윤곽은 그대로다."""
        far, v = root[0] + self.rig["fork"]["reach"][0], self.parts["body"][0]
        zs, by = np.arange(0, root[2] + 0.35, 0.02), []
        for z in zs:
            p = v[(np.abs(v[:, 2] - z) < 0.012) & (np.abs(v[:, 0]) < far)]
            a, b = p[p[:, 0] > 0], p[p[:, 0] < 0]
            y = lambda q: (q[:, 1].min() + q[:, 1].max()) / 2
            by.append(((a[:, 0].max() + b[:, 0].min()) / 2, (y(a) - y(b)) / 2) if len(a) and len(b) else (by[-1] if by else (0, 0)))
        by = line.blur(np.array(by), 1.5) * line.ease(root[2] + 0.2, root[2] + 0.05, zs)[:, None]
        for k, (v, t) in self.parts.items():
            on = np.abs(v[:, 0]) < far
            x, y = (np.interp(v[:, 2], zs, by[:, i], right=0) * on for i in (0, 1))
            self.parts[k] = (np.c_[v[:, 0] - x, v[:, 1] - y * np.tanh(v[:, 0] / 0.05), v[:, 2]], t)

    def posed(self, v: np.ndarray) -> np.ndarray:
        """마지막 자세의 몸. 입히기 셈(drape.cpp의 Body)과 같은 관절을 쓴다."""
        if self.fork is None:
            return v
        g, out, r = self.fork, v.copy(), self.rig["fork"]
        on = (np.abs(v[:, 0]) < g["root_x"] + r["reach"][1]) & (v[:, 2] < g["root"] + r["reach"][2])
        turn = lambda y, z, a: (y * np.cos(a) + z * np.sin(a), -y * np.sin(a) + z * np.cos(a))
        blend = lambda at, band, z: line.ease(at + band[0], at + band[1], z)[:, None]
        for s, (a, b) in zip((1, -1), g["rest"]):
            m = on & (v[:, 0] * s > 0)
            p = v[m]
            y, z = turn(p[:, 1], p[:, 2] - g["root"], a)
            upper = np.c_[p[:, 0], y, z + g["root"]]
            ky, kz = turn(0, g["bend_z"] - g["root"], a)
            y, z = turn(p[:, 1], p[:, 2] - g["bend_z"], a - b)
            lower = np.c_[p[:, 0], y + ky, z + kz + g["root"]]
            k, h = blend(g["bend_z"], g["bend_band"], p[:, 2]), blend(g["root"], g["root_band"], p[:, 2])
            out[m] = p * (1 - h) + (upper * (1 - k) + lower * k) * h
        return out

    def settle(self) -> None:
        """마지막 자세를 몸의 새 모양으로 굳힌다."""
        self.parts = {k: (self.posed(v), t) for k, (v, t) in self.parts.items()}
        self.fork = None

    def bare(self, clothes: list[tuple[np.ndarray, np.ndarray]]) -> np.ndarray:
        """옷에 덮이지 않은 살의 삼각형(꼭짓점 자리 9칸, 방향 9칸). 옷 끝에서 3 cm 안쪽부터는 눌린 살이 천을 뚫고 나오지 않게 뺀다."""
        out = []
        for v, t in self.parts.values():
            v = self.posed(v)
            c, hide, n = v[t].mean(1), np.zeros(len(t), bool), normals(v, t)
            for x, f in clothes:
                e = np.sort(np.stack([f, np.roll(f, -1, 1)], -1).reshape(-1, 2), 1)
                k, count = np.unique(e[:, 0] * len(x) + e[:, 1], return_counts=True)
                k = k[count == 1]
                deep = Points(x[np.unique(np.r_[k // len(x), k % len(x)])]).near(x)[0] if len(k) else np.full(len(x), np.inf)     # 천의 끝까지
                d, i = Points(x).near(c)
                m = normals(x, f)[i]
                over = ((m * n[t].mean(1)).sum(1) > 0) & (((c - x[i]) * m).sum(1) < 0.006)      # 등을 돌리고 곁을 지나는 천이나, 옷 위에 얹은 손 밑의 천은 살을 덮은 것이 아니다
                hide |= (d < 0.035) & (deep[i] > 0.025 + 2 * d) & over    # 살에서 뜬 앞섶은 비스듬히 보면 그만큼 더 깊이 들여다보인다
            t = t[~hide]
            out.append(np.concatenate([v[t].reshape(-1, 9), n[t].reshape(-1, 9)], 1))
        return np.concatenate(out).astype("f4")

    # ---------- 거리장
    def field(self, lo, hi, memory: dict) -> tuple:
        """칸마다 살갗까지의 거리(안쪽은 음수). memory = 천이 기억하는 불룩함 {"bend": 가운데 관절이 앞으로 나온 정도(m)}."""
        v = np.concatenate([p[0] for p in self.parts.values()])
        n = np.concatenate([normals(*p) for p in self.parts.values()])
        lo, hi = np.array(lo, float), np.array(hi, float)
        m = ((v > lo - 0.03) & (v < hi + 0.03)).all(1) & (np.abs(n).sum(1) > 0.5)          # 면에 쓰이지 않은 점은 방향이 없어 그 앞이 모두 살갗으로 읽힌다
        v, n = v[m], n[m]
        size = np.ceil((hi - lo) / CELL).astype(int) + 1
        ax = [lo[i] + CELL * np.arange(size[i]) for i in range(3)]
        q = np.stack(np.meshgrid(*ax, indexing="ij"), -1).reshape(-1, 3)
        d, i = Points(v).near(q, 4)
        s = np.einsum("nki,nki->nk", q[:, None] - v[i], n[i]).mean(1)
        out = np.where(np.abs(s) < 0.6 * CELL, s, np.sign(s) * d[:, 0]).reshape(size)
        x, y, z = ax[0][:, None, None], ax[1][None, :, None], ax[2][None, None]
        if self.fork:
            r, h = self.rig["fork"], self.fork["root"]
            soft = r["soft"]                     # 갈래 안쪽의 무른 살은 천에 눌려 들어간다
            out = out + soft["deep"] * line.ease(*soft["x"], np.abs(x)) * line.ease(h + soft["low"][0], h + soft["low"][1], z) * line.ease(h + soft["high"][0], h + soft["high"][1], z)
            if bulge := memory.get("bend"):
                b = r["bulge"]
                k = self.fork["bend_z"] + b["at"]
                out = out - bulge * np.exp(-((np.abs(x) - self.fork["bend_x"]) / b["x"]) ** 2 - np.where(z > k, (z - k) / b["up"], (z - k) / b["down"]) ** 2) / (1 + np.exp((y - b["front"]) / 0.01))
        for v, t in self.under:                  # 먼저 입은 옷. 솔기와 고리의 두께만큼 도톰하게 본다
            d, i = Points(v).near(q, 4)
            s = np.einsum("nki,nki->nk", q[:, None] - v[i], normals(v, t)[i]).mean(1)
            wide = np.median(np.linalg.norm(v[t] - v[np.roll(t, 1, 1)], axis=2)) * 1.15
            on = d[:, 0] ** 2 - s ** 2 < wide ** 2                      # 옷의 끝을 지나지 않은 자리
            out = np.minimum(out, np.where(on & (s > -0.03), s, np.where(s > 0, d[:, 0], 1)).reshape(size) - LAYER)
        return (*lo, CELL), size, out.astype("f4")


def push(x: np.ndarray, field: tuple, gap: float) -> np.ndarray:
    """거리장 안으로 gap보다 깊이 든 점을 밖으로 옮긴다."""
    lo, size, S = field
    g = np.stack(np.gradient(S, CELL), -1)
    for _ in range(4):
        u = np.clip((x - lo[:3]) / CELL, 0, size - 1.001)
        i = u.astype(int)
        f, d, n = u - i, np.zeros(len(x)), np.zeros((len(x), 3))
        for c in np.ndindex(2, 2, 2):
            w, at = np.prod(np.where(c, f, 1 - f), 1), tuple((i + c).T)
            d, n = d + w * S[at], n + w[:, None] * g[at]
        x = x + n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9) * np.clip(gap - d, 0, 0.004)[:, None]
    return x


# ---------- 옷본을 몸에 두르기
def rings(v: np.ndarray, reach: float, floor: tuple | None = None) -> tuple[np.ndarray, np.ndarray]:
    """높이마다 (왼쪽 갈래의 안쪽·바깥쪽 x, 앞·뒤 y, 몸통 앞·뒤 y, 몸통 바깥 x). floor = (높이, 앞뒤 반폭): 그 밑은 바닥에 닿는 부분이라 재지 않는다."""
    zs, out = np.arange(0, 1.8, 0.02), []
    for z in zs:
        p = v[(np.abs(v[:, 2] - z) < 0.008) & (np.abs(v[:, 0]) < reach)]
        if len(p) < 8:
            out.append(out[-1] if out else (0, 0.1, -0.05, 0.05, -0.05, 0.05, 0.1))
            continue
        q = p[p[:, 0] > 0]
        y = (-floor[1], floor[1]) if floor and z < floor[0] else (q[:, 1].min(), q[:, 1].max())
        out.append((q[:, 0].min(), q[:, 0].max(), *y, p[:, 1].min(), p[:, 1].max(), np.abs(p[:, 0]).max()))
    return zs, line.blur(np.array(out), 1.2)


def cross_at(edges: list[np.ndarray], y: np.ndarray) -> np.ndarray:
    c = np.concatenate(edges)
    o = np.argsort(c[:, 1])
    return np.interp(y, c[o, 1], c[o, 0])


def fork_place(p: Panel, fig: Figure) -> np.ndarray:
    """앞판이나 뒤판을 갈래의 앞뒤 절반에 두른다. 갈라지는 곳 위에서는 몸통으로 이어진다."""
    d, q, r_ = p.data, p.points, fig.rig["fork"]
    v = fig.parts["body"][0]
    zs, R = rings(v, fig.fork["root_x"] + r_["reach"][1], r_["floor"])
    y = q[:, 1]
    x0, x1 = cross_at([p.edges[k] for k in d["inner"]], y), cross_at([p.edges[k] for k in d["outer"]], y)
    f = np.clip((q[:, 0] - x0) / np.maximum(x1 - x0, 1e-6), 0, 1)
    r = np.stack([np.interp(y, zs, R[:, i]) for i in range(7)], -1)
    front, gap = d["face"] == "front", 0.014
    share = np.interp(y, *np.array(r_["share"], float).T)
    a = np.pi - f * 2 * np.pi * (share if front else 1 - share)
    s = -1 if front else 1
    cx, rx, cy, ry = (r[:, 0] + r[:, 1]) / 2, (r[:, 1] - r[:, 0]) / 2 + gap, (r[:, 2] + r[:, 3]) / 2, (r[:, 3] - r[:, 2]) / 2 + gap
    low = np.stack([np.maximum(cx + rx * np.cos(a), 0.004), cy + s * ry * np.sin(a)], -1)
    b = np.pi / 2 * (1 - f)
    trunk = np.stack([(r[:, 6] + gap) * np.cos(b), (r[:, 4] + r[:, 5]) / 2 + s * ((r[:, 5] - r[:, 4]) / 2 + gap) * np.sin(b)], -1)
    fork = max(min(p.edges[k][:, 1]) for k in d["inner"]) if len(d["inner"]) > 1 else np.inf
    w = line.ease(fork - 0.012, fork + 0.078, y)[:, None]
    xy = low * (1 - w) + trunk * w
    return np.c_[xy, y - 0.022 * np.exp(-((y - fork) / 0.03) ** 2) * (1 - f) ** 2]


def trunk_place(p: Panel, fig: Figure) -> np.ndarray:
    """앞판이나 뒤판을 몸통에 두른다. 팔구멍 위에서는 위 끝선까지 몸을 덮는다."""
    d, q = p.data, p.points
    v = fig.parts["body"][0]
    r_ = fig.rig["trunk"]
    tip = fig.joint(r_["joint"])
    hole = d.get("top", tip[2] - r_["drop"])      # 팔구멍 밑의 높이
    zs, R = rings(v, tip[0] + r_["reach"])
    y = q[:, 1]
    half = cross_at([p.edges[k] for k in d["outer"]], np.minimum(y, hole))
    f = np.clip(q[:, 0] / half, -1, 1)
    r = np.stack([np.interp(np.minimum(y, hole), zs, R[:, i]) for i in range(7)], -1)
    s, gap = (-1 if d["face"] == "front" else 1), 0.02
    b = np.pi / 2 * (1 - np.abs(f))
    low = np.stack([np.sign(f) * (np.minimum(r[:, 6], r_["half"]) + gap) * np.cos(b), (r[:, 4] + r[:, 5]) / 2 + s * ((r[:, 5] - r[:, 4]) / 2 + gap) * np.sin(b)], -1)
    roof = p.level(d["roof"], np.abs(q[:, 0]))
    t = np.clip((y - hole) / np.maximum(roof - hole, 1e-6), 0, 1)
    mid = tip[1]
    high = np.stack([q[:, 0], mid + (low[:, 1] - mid) * np.sqrt(np.clip(1 - t * t, 0, 1))], -1)
    w = line.ease(hole - 0.05, hole + 0.05, y)[:, None]
    return np.c_[low * (1 - w) + high * w, y + d.get("shift", 0)]


def tube_path(p: Panel, fig: Figure, s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """관절을 차례로 잇는 길에서 첫 관절에서 s만큼 간 자리와 나아가는 방향. 꺾이는 곳은 천이 돌 만큼 둥글린다."""
    r = fig.rig["tube"]
    q = np.array([fig.joint(k) for k in r["joints"]])
    if p.mirror and "other" in r:                # 두 쪽의 자세가 다르면 짝은 제 관절을 따라간다
        q = np.array([fig.joint(k) for k in r["other"]]) * [-1, 1, 1]
    step = np.diff(q, axis=0)
    long = np.linalg.norm(step, axis=1)
    way = step / long[:, None]
    at = np.arange(min(s.min(), 0) - 2 * BEND, max(s.max(), long.sum()) + 2 * BEND, 0.002)
    i = np.clip(np.searchsorted(np.cumsum(long), at), 0, len(long) - 1)
    row = q[i] + way[i] * (at - np.r_[0, np.cumsum(long)][i])[:, None]
    n = int(BEND / 0.002) | 1
    pad = np.r_[[row[0] + (row[0] - row[1]) * k for k in range(n // 2, 0, -1)], row, [row[-1] + (row[-1] - row[-2]) * k for k in range(1, n // 2 + 1)]]
    soft = np.stack([np.convolve(pad[:, k], np.ones(n) / n, "valid") for k in range(3)], 1)
    c, d = (np.stack([np.interp(s, at, v[:, k]) for k in range(3)], 1) for v in (soft, np.gradient(soft, axis=0)))
    return c, d / np.linalg.norm(d, axis=1, keepdims=True)


def tube_place(p: Panel, fig: Figure) -> np.ndarray:
    """소매처럼 관절을 따라 두른다. x가 음수인 쪽이 앞, 0이 바깥, 양 끝이 안쪽이다."""
    q = p.points
    c, along = tube_path(p, fig, fig.rig["tube"]["start"] - q[:, 1])
    out = np.array([1.0, 0, 0]) - along * along[:, :1]
    out /= np.linalg.norm(out, axis=1, keepdims=True)
    side = np.cross(along, out)
    side *= np.sign(side[:, 1:2])                # 뒤쪽
    e = p.outline
    half = np.array([np.abs(e[np.abs(e[:, 1] - y) < 0.006, 0]).max() if (np.abs(e[:, 1] - y) < 0.006).any() else 0 for y in q[:, 1]])
    half = np.maximum(half, np.abs(q[:, 0]) + 1e-4)
    wide = np.abs(p.edges[p.data["outer"][0]][:, 0]).max()
    turn = np.pi * q[:, 0] / np.maximum(half, wide * 0.35 + 0.65 * half)
    r = wide / np.pi
    return c + r * (np.cos(turn)[:, None] * out + np.sin(turn)[:, None] * side)


def coil_place(p: Panel, fig: Figure) -> np.ndarray:
    """긴 천을 기둥에 감는다. 너비는 여러 번 접어 모아 쥔 채 시작하고, 놓으면 제 무게로 내려앉아 겹친다. x가 감는 쪽, y가 너비다."""
    r_, d, q = fig.rig["coil"], p.data["wind"], p.points
    tip = fig.joint(r_["joint"])
    v = np.concatenate([a[0] for a in fig.parts.values()])
    v = v[(np.abs(v[:, 2] - tip[2]) < 0.02) & (np.hypot(*(v[:, :2] - tip[:2]).T) < r_["reach"])]
    if len(v) < 8:
        raise GarmentError("joint 높이에 감을 몸이 없습니다.", "rig.coil")
    mid, half = (v[:, :2].max(0) + v[:, :2].min(0)) / 2, (v[:, :2].max(0) - v[:, :2].min(0)) / 2
    lo, hi = q.min(0), q.max(0)
    folds, wide = d.get("folds", 4), hi[1] - lo[1]
    deep = np.sqrt(max((wide / 2 / folds) ** 2 - (d["gather"] / 2 / folds) ** 2, 0))          # 접은 한 겹의 깊이
    a = np.linspace(0, 2 * np.pi * d["turns"], 721)
    ring = lambda gap, a, out: np.stack([(half[0] + gap + d.get("step", deep) * a / 2 / np.pi + out) * np.sin(a + start), -(half[1] + gap + d.get("step", deep) * a / 2 / np.pi + out) * np.cos(a + start)], -1)
    start, long = np.radians(d.get("from", 0)), lambda gap: np.linalg.norm(np.diff(ring(gap, a, deep / 2), axis=0), axis=1)
    near, far = 0.002, 1.0
    if long(near).sum() > hi[0] - lo[0]:
        raise GarmentError(f"{d['turns']}바퀴를 감기에 천이 짧습니다. {long(near).sum() * 100:.0f} cm는 되어야 합니다.", f"panels.{p.name}")
    for _ in range(40):
        gap = (near + far) / 2
        near, far = (gap, far) if long(gap).sum() < hi[0] - lo[0] else (near, gap)
    at = np.interp(q[:, 0] - lo[0], np.r_[0, np.cumsum(long(near))], a)
    down, turn = (hi[1] - q[:, 1]) / wide, at / 2 / np.pi
    sway = d.get("sway", 0) * (np.sin(at + 1) + 0.6 * np.sin(2 * at + 4)) * np.sin(np.pi * down)
    row = folds * down + d.get("lean", 0) * turn + sway
    xy = mid + ring(near, at, deep * np.abs(2 * (row % 1) - 1))
    z = tip[2] + d.get("rise", 0) - d["gather"] * down - d.get("drop", 0) * turn
    b, n = (np.concatenate(k) for k in zip(*((v, normals(v, t)) for v, t in fig.parts.values())))      # 기둥 밑에서 퍼지는 몸 위로 들어 올려 둔다
    b = b[(n[:, 2] > 0.25) & (b[:, 2] < tip[2]) & (b[:, 2] > tip[2] - 0.3) & (np.hypot(*(b[:, :2] - tip[:2]).T) < 0.4)]
    if len(b):
        far, i = Points(np.c_[b[:, :2], b[:, 0] * 0]).near(np.c_[xy, xy[:, 0] * 0])
        need = np.where(far < 0.03, b[i, 2] + 0.012 - z, 0)
        bins = np.round((at - at.min()) / 0.05).astype(int)
        lift = np.zeros(bins.max() + 1)
        np.maximum.at(lift, bins, need)
        z = z + np.interp(at - at.min(), np.arange(len(lift)) * 0.05, np.convolve(np.pad(lift, 4, "edge"), np.ones(9) / 9, "valid"))
    return np.c_[xy, z]


def dress(s: Sewn, fig: Figure) -> np.ndarray:
    """꼭짓점마다 입히기를 시작할 자리."""
    x, count = np.zeros((s.count, 3)), np.zeros(s.count)
    for p, ids in zip(s.panels, s.ids):
        at = {"fork": fork_place, "trunk": trunk_place, "tube": tube_place, "coil": coil_place}[p.data["on"]](p, fig)
        if p.mirror:
            at = at * [-1, 1, 1]
        np.add.at(x, ids, at)
        np.add.at(count, ids, 1)
    x /= count[:, None]
    for a, b in s.pairs:                         # 한가운데 솔기는 몸의 가운데에서 시작한다
        if a[1] == b[1] and s.panels[a[0]].name.rstrip("~") == s.panels[b[0]].name.rstrip("~"):
            x[s.ids[a[0]][s.panels[a[0]].on[a[1]]], 0] = 0
    return x


def outward(s: Sewn, x: np.ndarray, field: tuple) -> None:
    """조각마다 면의 겉이 몸 바깥을 보게 뒤집는다."""
    lo, size, S = field
    g = np.stack(np.gradient(S), -1)
    for i in range(len(s.panels)):
        m = np.flatnonzero(s.part == i)
        t = s.faces[m]
        n = np.cross(x[t[:, 1]] - x[t[:, 0]], x[t[:, 2]] - x[t[:, 0]])
        k = np.clip(((x[t].mean(1) - lo[:3]) / lo[3]).round().astype(int), 0, size - 1)
        if np.einsum("ij,ij->", n, g[k[:, 0], k[:, 1], k[:, 2]]) < 0:
            s.faces[m], s.sheet[m] = t[:, ::-1], s.sheet[m][:, ::-1]
