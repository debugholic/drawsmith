"""다 지은 겉모습을 통째로 휘어 비례를 바꾼다 (ARCHITECTURE.md D-40).

살, 옷, 신, 올을 하나하나 다시 짓지 않는다. 이음점 사이의 토막마다 길이와 굵기의 배수를 정하고, 공간의 모든 점이 가까운 토막을 따라간다.
어떤 토막이 있는지, 얼마나 줄이는지는 모두 파일이 정한다.

비례 파일:
    {"format": "drawsmith.warp/1", "joints": "body.json", "unit": 0.257,      이음점이 든 몸 파일과 그 길이 단위(m)
     "points": [{"name": "p", "from": "a", "move": [0, 0, -0.05]},               이음점에서 옮겨 만든 점(선택)
                {"name": "q", "from": "a", "to": "b", "part": 0.5}],             두 이음점 사이의 점
     "start": "a", "ground": "g",                                                제자리에 두고 셈을 시작하는 점, 땅까지의 높이를 지킬 점
     "groups": {"trunk": {"long": 0.7, "wide": 0.8, "reach": 0.14}},             토막 무리마다 길이와 굵기의 배수, 겉까지의 거리(m)
     "bones": [{"from": "a", "to": "b", "group": "trunk"},                       앞에서 놓인 점에서 뻗는 차례로
               {"from": "a", "way": [0, 0, -1], "length": 0.5, "group": "hem"}],  점 대신 쪽을 적으면 그쪽으로 이어진 셈 친다
     "whole": [{"at": "b", "scale": 1, "center": "c", "move": [0, 0, 0], "size": [0.15, 0.19, 0.23]}],   모양을 지키고 크기만 바꿀 덩어리
     "parts": [{"materials": ["top.*"], "groups": ["trunk"], "whole": true},     재질마다 따라갈 무리. 먼저 맞는 줄을 쓴다
               {"materials": ["*"]}]}
parts의 줄에 "height": [아래, 위]나 "side": 거리(m)를 적으면 그 높이와 가운데에서 그만큼 떨어진 점만 그 줄을 쓴다. 좌표는 장면 좌표(m)다.
"""
from __future__ import annotations

import fnmatch
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from .engine import LightError

FORMAT = "drawsmith.warp/1"
KEYS = {"format", "note", "joints", "unit", "points", "start", "ground", "groups", "bones", "whole", "parts"}
STEP = 0.01                                   # 미리 셈해 두는 격자의 간격(m)
ROOM = 0.35                                   # 이음점들 바깥으로 셈해 둘 거리(m)
SHARP = 3.2                                   # 가까운 토막이 이기는 정도. 낮으면 이음매가 넓게 풀리고 높으면 꺾인다


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


class Field:
    """격자에 셈해 둔 휨 하나. 점마다 (새 자리 3, 방향을 옮기는 표 9, 굵기의 배수 1)."""

    def __init__(self, f, low, high):
        self.low = low
        self.n = np.ceil((high - low) / STEP).astype(int) + 1
        grid = np.stack(np.meshgrid(*[low[k] + np.arange(self.n[k]) * STEP for k in range(3)], indexing="ij"), -1).reshape(-1, 3)
        with ThreadPoolExecutor() as pool:
            to = np.concatenate(list(pool.map(f, np.array_split(grid, 1 + len(grid) // 100000)))).reshape(*self.n, 3)
        turn = np.stack(np.gradient(to, STEP, axis=(0, 1, 2)), -1)
        size = np.linalg.det(turn)
        normal = np.linalg.inv(np.where(np.abs(size)[..., None, None] > 1e-4, turn, np.eye(3))).swapaxes(-1, -2)
        self.table = np.concatenate([to, normal.reshape(*self.n, 9), np.cbrt(np.clip(size, 1e-3, None))[..., None]], -1).astype("f4")

    def __call__(self, p: np.ndarray) -> np.ndarray:
        out = np.empty((len(p), 13), "f4")
        for k in range(0, len(p), 1000000):
            q = (p[k:k + 1000000] - self.low) / STEP
            x = np.clip(q, 0, self.n - 1.001)
            i = x.astype(int)
            t, got = (x - i).astype("f4"), 0
            for c in range(8):
                b = [(c >> m) & 1 for m in range(3)]
                w = np.prod([t[:, m] if b[m] else 1 - t[:, m] for m in range(3)], 0)
                got = got + w[:, None] * self.table[i[:, 0] + b[0], i[:, 1] + b[1], i[:, 2] + b[2]]
            out[k:k + 1000000] = got
            out[k:k + 1000000, :3] += (q - x) * STEP                                  # 격자 바깥은 가장자리를 따라 그대로 밀려난다
        return out


class Warp:
    def __init__(self, path):
        path = Path(path)
        self.d = d = self.read(path)
        if not isinstance(d, dict) or d.get("format") != FORMAT:
            raise LightError(f"format은 {FORMAT!r}이어야 합니다.", str(path))
        if lost := sorted(set(d) - KEYS):
            raise LightError(f"모르는 항목: {', '.join(lost)}", str(path))
        if lost := sorted({"joints", "start", "groups", "bones", "parts"} - set(d)):
            raise LightError(f"필요한 항목이 없습니다: {', '.join(lost)}", str(path))
        joints = self.read(path.parent / Path(d["joints"]).expanduser()).get("joints")
        if not isinstance(joints, dict):
            raise LightError("이음점(joints)이 든 몸 파일이어야 합니다.", "joints")
        size = d.get("unit", 1)
        self.at = {k: np.array([v[0], -v[2], v[1]], float) * size for k, v in joints.items()}
        for p in d.get("points", []):
            a = self.point(p["from"], "points")
            if "to" in p:
                a = a + (self.point(p["to"], "points") - a) * p.get("part", 0.5)
            self.at[p["name"]] = a + np.array(p.get("move", [0, 0, 0]), float)
        self.solve()
        self.fields: dict = {}

    @staticmethod
    def read(path: Path):
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            raise LightError("파일이 없습니다.", str(path)) from None
        except json.JSONDecodeError as exc:
            raise LightError(f"JSON이 아닙니다: {exc}", str(path)) from None

    def point(self, name: str, where: str) -> np.ndarray:
        if name not in self.at:
            raise LightError(f"없는 이음점입니다: {name!r}", where)
        return self.at[name]

    def solve(self) -> None:
        """토막을 차례로 놓아 이음점의 새 자리를 정한다."""
        d = self.d
        self.to = {d["start"]: self.point(d["start"], "start").copy()}
        self.bones, wide, last = [], {}, {}
        for i, b in enumerate(d["bones"]):
            where = f"bones[{i}]"
            g = d["groups"].get(b.get("group"))
            if g is None or not {"long", "wide", "reach"} <= set(g) or min(g["long"], g["wide"], g["reach"]) <= 0:
                raise LightError("group은 groups에 있고 long, wide, reach가 모두 0보다 커야 합니다.", where)
            a = self.point(b["from"], where)
            if b["from"] not in self.to:
                raise LightError(f"아직 놓이지 않은 점에서 시작합니다: {b['from']!r}", where)
            if "to" in b:
                way = self.point(b["to"], where) - a
                length = float(np.linalg.norm(way))
                self.to[b["to"]] = self.to[b["from"]] + way * g["long"]
                last[b["to"]] = g["wide"]
            else:
                way, length = np.array(b["way"], float), b["length"]
            wide.setdefault(b["from"], g["wide"])
            self.bones.append((b["group"], a, unit(way), length, self.to[b["from"]], g["long"], g["wide"], g["reach"]))
        self.drop = 0.0
        if g := d.get("ground"):
            if g not in self.to:
                raise LightError(f"놓이지 않은 점입니다: {g!r}", "ground")
            self.drop = self.to[g][2] - self.at[g][2] * wide.get(g, last.get(g, 1))                 # 땅에서 이 점까지는 거기서 뻗는 토막(없으면 거기서 끝난 토막)의 굵기만큼 준다
        self.wholes = []
        for i, w in enumerate(d.get("whole", [])):
            a = self.point(w["at"], f"whole[{i}]")
            if w["at"] not in self.to:
                raise LightError(f"놓이지 않은 점입니다: {w['at']!r}", f"whole[{i}]")
            self.wholes.append((a, self.to[w["at"]], w.get("scale", 1), self.point(w.get("center", w["at"]), f"whole[{i}]") + np.array(w.get("move", [0, 0, 0]), float), np.array(w["size"], float)))

    def bend(self, groups, whole: bool):
        """groups의 토막과 덩어리를 따라가는 휨."""
        bones = [b for b in self.bones if groups is None or b[0] in groups]
        wholes = self.wholes if whole else []
        if not bones and not wholes:
            raise LightError("따라갈 토막이 하나도 없습니다.", "parts.groups")

        def f(p):
            far, to = [], []
            for _, a, way, length, new, long, wide, reach in bones:
                v = p - a
                t = v @ way
                c = np.clip(t, 0, length)
                out = v - np.outer(t, way)
                far.append(np.linalg.norm(v - np.outer(c, way), axis=1) / reach)
                to.append(new + np.outer(c * long + (t - c) * wide, way) + out * wide)
            for a, new, scale, center, size in wholes:
                far.append(np.linalg.norm((p - center) / size, axis=1))
                to.append(new + (p - a) * scale)
            far = np.array(far)
            w = np.exp(-SHARP * (far ** 2 - far.min(0) ** 2))
            w /= w.sum(0)
            return sum(a[:, None] * b for a, b in zip(w, to)) - [0, 0, self.drop]
        return f

    def field(self, part: dict) -> Field:
        groups, whole = part.get("groups"), part.get("whole", True)
        key = None if groups is None else tuple(sorted(groups)), whole
        if key not in self.fields:
            p = np.array(list(self.at.values()))
            self.fields[key] = Field(self.bend(groups, whole), p.min(0) - ROOM, p.max(0) + ROOM)
        return self.fields[key]

    def __call__(self, name: str, p: np.ndarray) -> np.ndarray:
        """재질 name의 점들 → Field가 주는 13칸."""
        out, left = np.empty((len(p), 13), "f4"), np.ones(len(p), bool)
        for part in self.d["parts"]:
            if not any(fnmatch.fnmatch(name, m) for m in part.get("materials", ["*"])):
                continue
            low, high = part.get("height", [-np.inf, np.inf])
            on = left & (p[:, 2] > low) & (p[:, 2] < high) & (np.abs(p[:, 0]) > part.get("side", -1))
            if on.any():
                out[on] = self.field(part)(p[on])
                left &= ~on
            if not left.any():
                return out
        raise LightError(f"재질 {name}이 따라갈 줄이 없습니다. 끝에 {{\"materials\": [\"*\"]}}를 적으세요.", "parts")

    def shapes(self, shapes: list) -> list:
        """장면에 넣을 모양들을 휜다. 면은 자리와 방향을, 올은 두 끝과 굵기를 옮긴다."""
        out = []
        for s in shapes:
            new = {}
            for name, v in s.items():
                if isinstance(v, np.ndarray):
                    e, a, b = v.copy(), self(name, v[:, :3]), self(name, v[:, 3:6])
                    e[:, :3], e[:, 3:6] = a[:, :3], b[:, :3]
                    e[:, 6] *= a[:, 12]
                    e[:, 7] *= b[:, 12]
                    new[name] = e
                    continue
                tri, value, more = v
                got = self(name, tri.reshape(-1, 3))
                if more is not None:
                    n = np.einsum("nij,nj->ni", got[:, 3:12].reshape(-1, 3, 3), more[:, :9].reshape(-1, 3))
                    more = more.copy()
                    more[:, :9] = unit(n).reshape(-1, 9)
                new[name] = got[:, :3].reshape(-1, 3, 3), value, more
            out.append(new)
        return out
