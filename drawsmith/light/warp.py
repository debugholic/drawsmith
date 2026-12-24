"""다 지은 겉모습을 통째로 휘어 비례를 바꾼다 (ARCHITECTURE.md D-40).

살, 옷, 신, 올을 하나하나 다시 짓지 않는다. 이음점 사이의 토막마다 길이와 굵기의 배수를 정하고, 공간의 모든 점이 가까운 토막을 따라간다.
어떤 토막이 있는지, 얼마나 줄이는지는 모두 파일이 정한다.

비례 파일:
    {"format": "drawsmith.warp/1", "joints": "body.json", "unit": 0.257,      이음점이 든 몸 파일(여럿이면 목록)과 그 길이 단위(m)
     "points": [{"name": "p", "from": "a", "move": [0, 0, -0.05]},               이음점에서 옮겨 만든 점(선택)
                {"name": "q", "from": "a", "to": "b", "part": 0.5},              두 이음점 사이의 점
                {"name": "r", "from": ["a", "b", "c"]}],                         여러 이음점의 가운데
     "start": "a", "ground": "g",                                                제자리에 두고 셈을 시작하는 점, 땅까지의 높이를 지킬 점
     "groups": {"trunk": {"long": 0.7, "wide": 0.8, "reach": 0.14}},             토막 무리마다 길이와 굵기의 배수, 겉까지의 거리(m)
     "bones": [{"from": "a", "to": "b", "group": "trunk"},                       앞에서 놓인 점에서 뻗는 차례로
               {"from": "a", "way": [0, 0, -1], "length": 0.5, "group": "hem"}],  점 대신 쪽을 적으면 그쪽으로 이어진 셈 친다
     "whole": [{"at": "b", "scale": 1, "center": "c", "move": [0, 0, 0], "size": [0.15, 0.19, 0.23]}],   모양을 지키고 크기만 바꿀 덩어리
     "parts": [{"materials": ["top.*"], "groups": ["trunk"], "whole": true},     재질마다 따라갈 무리. 먼저 맞는 줄을 쓴다
               {"materials": ["*"]}],
     "soft": [{"materials": ["skin"], "groups": ["end"], "smooth": 0.006, "puff": 0.002, "follow": ["plate*"]}]}   휜 뒤에 그 토막 둘레의 겉을 펴고 부풀리기(선택)
soft의 smooth = 이보다 잔 굴곡을 편다(m), puff = 겉에서 바깥으로 붙일 두께(m), follow = 가까운 겉을 따라 함께 옮길 재질. 비례를 바꾼 뒤의 크기로 적는다.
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
KEYS = {"format", "note", "joints", "unit", "points", "start", "ground", "groups", "bones", "whole", "parts", "soft"}
STEP = 0.01                                   # 미리 셈해 두는 격자의 간격(m)
ROOM = 0.35                                   # 이음점들 바깥으로 셈해 둘 거리(m)
WELD = 1e-5                                   # 이보다 가까운 꼭짓점은 같은 점으로 본다(m)
HOLD = 0.006                                  # 따라가는 것(follow)에서 이만큼 안쪽은 펴지 않는다(m). 펴면 그 위에 얹힌 것이 구겨진다
FAINT = 1e-3                                  # 토막에 딸린 몫이 이보다 작은 점은 펴지 않는다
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
        joints = {}
        for name in [d["joints"]] if isinstance(d["joints"], str) else d["joints"]:
            got = self.read(path.parent / Path(name).expanduser()).get("joints")
            if not isinstance(got, dict):
                raise LightError("이음점(joints)이 든 몸 파일이어야 합니다.", "joints")
            joints.update(got)
        size = d.get("unit", 1)
        self.at = {k: np.array([v[0], -v[2], v[1]], float) * size for k, v in joints.items()}
        for p in d.get("points", []):
            a = np.mean([self.point(k, "points") for k in ([p["from"]] if isinstance(p["from"], str) else p["from"])], 0)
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

    def near(self, p: np.ndarray, groups) -> np.ndarray:
        """휜 뒤의 점마다 groups의 토막에 딸린 몫(0~1)."""
        far = []
        for _, _, way, length, new, long, wide, reach in self.bones:
            v = p + [0, 0, self.drop] - new
            far.append(np.linalg.norm(v - np.outer(np.clip(v @ way, 0, length * long), way), axis=1) / (reach * wide))
        far = np.array(far)
        w = np.exp(-SHARP * (far ** 2 - far.min(0) ** 2))
        return w[[b[0] in groups for b in self.bones]].sum(0) / w.sum(0) * np.clip(3 - far.min(0), 0, 1)

    def soften(self, shapes: list) -> list:
        """soft에 적은 대로 휜 겉을 펴고 부풀린다. 다 놓인 뒤에 한 번 부른다."""
        for i, d in enumerate(self.d.get("soft", [])):
            where = f"soft[{i}]"
            if lost := sorted(set(d) - {"materials", "groups", "smooth", "puff", "follow"}):
                raise LightError(f"모르는 항목: {', '.join(lost)}", where)
            if lost := sorted({"materials", "groups"} - set(d)):
                raise LightError(f"필요한 항목이 없습니다: {', '.join(lost)}", where)
            if lost := sorted(set(d["groups"]) - set(self.d["groups"])):
                raise LightError(f"없는 무리입니다: {', '.join(lost)}", f"{where}.groups")
            mine = lambda name, key: any(fnmatch.fnmatch(name, m) for m in d.get(key, []))
            was, moved = [], []
            held = [v[0].reshape(-1, 3) for s in shapes for name, v in s.items() if not isinstance(v, np.ndarray) and mine(name, "follow")]
            held = np.unique(np.round(np.concatenate(held) / HOLD * 4), axis=0) * HOLD / 4 if held else np.empty((0, 3))
            for s in shapes:
                for name, v in s.items():
                    if isinstance(v, np.ndarray) or not mine(name, "materials"):
                        continue
                    tri, value, more = v
                    if (got := self.skin(tri, more, d, held)) is not None:
                        s[name] = got[0], value, got[1]
                        was.append(got[2])
                        moved.append(got[3])
            if not was:
                raise LightError("그 토막 둘레에 펼 겉이 없습니다.", where)
            was, moved = np.concatenate(was), np.concatenate(moved)
            for s in shapes:
                for name, v in s.items():
                    if not isinstance(v, np.ndarray) and mine(name, "follow"):
                        s[name] = v[0] + carried(v[0].reshape(-1, 3), was, moved).reshape(-1, 3, 3), *v[1:]
        return shapes

    def skin(self, tri: np.ndarray, more, d: dict, held: np.ndarray):
        """겉 하나를 펴고 부풀린다. (면, 방향, 움직인 점의 옛 자리, 옮긴 만큼). held 가까이는 부풀리기만 한다. 그 토막에 딸린 점이 없으면 None."""
        p = tri.reshape(-1, 3)
        w = np.clip(self.near(p, d["groups"]) - FAINT, 0, None)        # 옮길 면과 두는 면이 함께 쓰는 점은 0이라야 조금도 어긋나지 않는다. 어긋나면 다음 줄이 펼 때 거기가 찢어진다
        on = (w > 0).reshape(-1, 3).any(1)
        if not on.any():
            return None
        _, first, name = np.unique(np.round(p.reshape(-1, 3, 3)[on].reshape(-1, 3) / WELD).astype(np.int64), axis=0, return_index=True, return_inverse=True)
        t, old = name.reshape(-1, 3), tri[on].reshape(-1, 3)[first]
        w = w.reshape(-1, 3)[on].reshape(-1)[first][:, None]
        e = np.unique(np.sort(np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]), 1), axis=0)
        e = e[e[:, 0] != e[:, 1]]
        a, b = np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]]
        share = np.maximum(np.bincount(a, minlength=len(old)), 1)[:, None]
        even = lambda x: np.stack([np.bincount(a, c[b], len(old)) for c in x.T], 1) / share
        step, new = float(np.sqrt(np.mean(np.sum((old[a] - old[b]) ** 2, 1)))), old
        loose = w * np.clip((apart(old, held) / HOLD - 0.3) / 0.7, 0, 1)[:, None]
        for _ in range(int(np.ceil(2 * (d.get("smooth", 0) / step) ** 2))):
            new = new + loose * (even(new) - new)
        n = around(new, t)
        for _ in range(int(np.ceil(2 * (d.get("smooth", 0) / step) ** 2))):
            n = unit(even(n))
        new = new + n * w * d.get("puff", 0)
        out = tri.copy()
        out[on] = new[t]
        if more is not None:
            more = more.copy()
            k = np.clip(w[t], 0, 1)
            more[on, :9] = unit(more[on, :9].reshape(-1, 3, 3) * (1 - k) + around(new, t)[t] * k).reshape(-1, 9)
        return out, more, old, new - old


def around(v: np.ndarray, t: np.ndarray) -> np.ndarray:
    """꼭짓점마다 둘레 면의 방향을 고른 것."""
    c = v[t]
    n = np.cross(c[:, 1] - c[:, 0], c[:, 2] - c[:, 0])
    return unit(np.stack([np.bincount(t.ravel(), np.repeat(n[:, k], 3), len(v)) for k in range(3)], 1))


def apart(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    """점 p마다 q의 가장 가까운 점까지의 거리."""
    if not len(q):
        return np.full(len(p), np.inf)
    return np.concatenate([np.sqrt(((p[k:k + 500, None] - q[None]) ** 2).sum(-1).min(1)) for k in range(0, len(p), 500)])


def carried(p: np.ndarray, was: np.ndarray, moved: np.ndarray, count: int = 12) -> np.ndarray:
    """점 p가 가까운 겉의 점들(was)이 옮겨 간 만큼(moved)을 따라가는 양."""
    q, back = np.unique(p, axis=0, return_inverse=True)
    out = np.empty_like(q, dtype=float)
    for k in range(0, len(q), 500):
        far = ((q[k:k + 500, None] - was[None]) ** 2).sum(-1)
        i = np.argpartition(far, min(count, len(was) - 1), 1)[:, :count]
        w = 1 / (np.take_along_axis(far, i, 1) + 1e-8)
        out[k:k + 500] = (w[..., None] * moved[i]).sum(1) / w.sum(1)[:, None]
    return out[back.reshape(-1)]
