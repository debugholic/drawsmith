"""옷 위에 차는 것(`drawsmith.gear/1`) → 사물 파일 (ARCHITECTURE.md D-56).

허리띠, 어깨나 골반에 걸친 띠, 버클, 띠에 매단 칼, 팔 보호대, 장화는 몸과 옷의 굵기를 재어 지어야 뜨거나 파묻히지 않는다. 길이의 단위는 cm, 자리는 장면의 좌표(z가 위, 앞이 -y)다.

    {"format": "drawsmith.gear/1", "rig": "rig.json",
     "materials": {"belt": {...}, ...},                                                             사물 파일의 재질과 같다
     "parts": [
       {"make": "band", "name": "belt", "material": "belt", "at": [0, 0, 107], "up": [0, 0, 1], "wide": 4, "thick": 0.36, "sink": 0.3,
        "buckle": {"angle": 3, "material": "brass", "hole": "hole", "tail": 15.5, "holes": [3.65, 8.65], "keeper": 6.1}},
       {"make": "put", "name": "sword", "file": "sword.json", "at": [...], "along": [...], "face": [...]},  사물 파일을 놓는다. along = 사물의 z축이 갈 쪽, face = x축이 볼 쪽
       {"make": "hang", "material": "belt", "from": "belt", "angle": 64, "to": "sword", "at": [1, 1.4, 21], "wide": 2.2, "thick": 0.3, "out": 0.8, "stud": "brass"},
       {"make": "guard", "material": "brace", "from": "elbow.left", "to": "wrist.left", "between": [0.3, 0.9], "gap": 0.12, "thick": 0.28, "straps": [0.09, 0.5, 0.9], "strap": "belt"},
       {"make": "boot", ...}]}                                                                        boot.py

띠는 at을 지나고 up에 수직인 자리에서 --over로 준 옷을 감싼 줄자처럼 두른다. sink = 천을 누르고 들어간 깊이. angle은 앞(-y)이 0이고 몸의 왼쪽(+x)이 90인 각(도)이다.
hang의 at은 매달 사물의 좌표이고, x는 띠에 가까운 쪽으로 뒤집는다. guard의 straps는 보호대 길이에서 띠가 지날 자리(0~1)다.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from drawsmith.light import object as thing

from .boot import boot
from .figure import Figure, beside
from .garment import GarmentError, known, need, read_json
from .wear import open_

FORMAT = "drawsmith.gear/1"
CM = 100
MAKES = {"band": {"at", "up", "wide", "thick", "sink", "buckle"}, "put": {"file", "at", "along", "face"}, "hang": {"from", "to", "angle", "at", "wide", "thick", "out", "stud"},
         "guard": {"from", "to", "between", "gap", "thick", "straps", "strap", "reach"}, "boot": {"joints", "high", "room", "slump", "bend", "seed", "cuff", "inside", "welt", "sole"}}
NEED = {"band": ("material", "at", "wide"), "put": ("file", "at", "along", "face"), "hang": ("material", "from", "to", "angle", "at"), "guard": ("material", "from", "to"), "boot": ("material", "joints")}
BUCKLE = {"angle", "material", "hole", "tail", "holes", "keeper"}
AROUND = np.linspace(-np.pi, np.pi, 360, endpoint=False)
LOOK = np.linspace(-np.pi, np.pi, 240, endpoint=False)


def unit(v) -> np.ndarray:
    v = np.asarray(v, float)
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def even(a: np.ndarray, k: int, axis: int, mode: str) -> np.ndarray:
    """이웃 k개와 고르게."""
    w = np.hanning(2 * k + 3)[1:-1]
    pad = [(0, 0)] * a.ndim
    pad[axis] = (k, k)
    return np.apply_along_axis(lambda v: np.convolve(v, w / w.sum(), "valid"), axis, np.pad(a, pad, mode=mode))


def tape(q: np.ndarray, angles: np.ndarray = AROUND) -> tuple[np.ndarray, np.ndarray]:
    """평면의 점을 감싼 줄자: (가운데, 각마다의 반지름)."""
    c = (q.min(0) + q.max(0)) / 2
    far = np.max((q - c) @ np.stack([np.cos(LOOK), np.sin(LOOK)]), axis=0)
    turn = np.cos(angles[:, None] - LOOK[None])
    return c, np.where(turn > 0.08, far / np.maximum(turn, 0.08), np.inf).min(1)


def net(material: str, rows, close: bool = True) -> dict:
    r = np.asarray(rows, float)
    return {"make": "net", "material": material, "rows": np.round(np.concatenate([r, r[:, :1]], 1) if close else r, 3).tolist()}


def tube(material: str, path, size) -> dict:
    return {"make": "tube", "material": material, "path": np.round(np.asarray(path, float), 3).tolist(), "size": size}


def squared(v: np.ndarray, e: float) -> np.ndarray:
    return np.sign(v) * np.abs(v) ** e


class Band:
    """옷을 감은 띠. at(각, 폭의 자리 -1~1, 옷에서 뜬 거리)로 겉의 자리를 읽는다."""

    def __init__(self, cloth: np.ndarray, part: dict, where: str):
        self.half, self.thick, self.material = part["wide"] / 2, part.get("thick", 0.35), part["material"]
        self.n = unit(part.get("up", [0, 0, 1]))
        self.u = unit(np.array([1.0, 0, 0]) - self.n * self.n[0])
        self.v = np.cross(self.n, self.u)
        o, rings = np.array(part["at"], float), []
        for h in (0, -self.half, self.half):
            p = cloth[np.abs((cloth - o) @ self.n - h) < 0.6]
            if len(p) < 40:
                raise GarmentError("이 높이에 옷이 없습니다. at을 확인하십시오.", where)
            c, r = tape(np.stack([(p - o) @ self.u, (p - o) @ self.v], 1))
            rings.append((c, r))
        c0 = rings[0][0]
        self.c, self.r = o + c0[0] * self.u + c0[1] * self.v, []
        spoke = np.stack([np.cos(AROUND), np.sin(AROUND)], 1)
        edge = [even(np.linalg.norm(c - c0 + r[:, None] * spoke, axis=1), 15, 0, "wrap") for c, r in rings[1:]]
        mean = (edge[0] + edge[1]) / 2                                                       # 가죽은 폭 안에서 조금만 기운다
        self.r = [mean + np.clip(e - mean, -0.35, 0.35) - part.get("sink", 0.3) for e in edge]

    def radius(self, a, t):
        k = (t + 1) / 2
        return np.interp(a, AROUND, self.r[0], period=2 * np.pi) * (1 - k) + np.interp(a, AROUND, self.r[1], period=2 * np.pi) * k

    def at(self, a, t, up) -> np.ndarray:
        a, t, up = np.broadcast_arrays(np.asarray(a, float), t, up)
        r = (self.radius(a, t) + up)[..., None]
        return self.c + self.n * (t * self.half)[..., None] + r * (np.cos(a)[..., None] * self.u + np.sin(a)[..., None] * self.v)

    def along(self, a0: float, x) -> np.ndarray:
        """각 a0에서 띠를 따라 x cm 간 각."""
        return a0 + np.asarray(x, float) / self.radius(a0, -1)

    def strip(self, a, share=1.0, up=0.0) -> dict:
        """모서리를 굴리고 양 가장자리에 눌린 줄을 낸 가죽. share = 폭의 몫, up = 옷에서 뜬 거리."""
        e, a = 0.16 / self.half, np.asarray(a, float)
        side = [(-1, -0.45), (-1, 0.35), (-1 + e * 0.35, 0.8), (-1 + e, 1), (-1 + 2.2 * e, 0.98), (-1 + 2.9 * e, 0.8), (-1 + 3.6 * e, 0.98), (-0.5, 1.03)]
        share, up = np.broadcast_to(share, a.shape), np.broadcast_to(up, a.shape)
        return net(self.material, [self.at(a, t * share, up + h * self.thick) for t, h in [*side, (0, 1.05), *((-t, h) for t, h in side[::-1])]], False)


def buckle(b: Band, d: dict) -> list:
    """네모 틀과 침, 틀을 지나 띠 위에 누운 끝, 구멍, 끝을 잡는 고리."""
    a0, k = -np.pi / 2 + np.radians(d.get("angle", 0)), b.half / 2
    on, metal, tail = (lambda x: b.along(a0, x)), d["material"], d.get("tail", 15.5)
    x = np.linspace(-2.6 * k, tail, 150)
    up = np.interp(x, np.array([-2.6, -1.4, 0.9, 2.0, 3.4]) * k, [0.02, 0.30, 0.62, 0.66, 0.44]) - 0.08 * np.clip((x - 3.4 * k) / max(tail - 3.4 * k, 1), 0, 1)
    up = even(up, 4, 0, "edge")
    end = np.clip((x - tail + 1.45 * b.half) / (1.45 * b.half), 0, 1)
    out = [b.strip(on(x), 0.965 * np.sqrt(np.clip(1 - end**2, 0.0004, 1)), up)]
    q = np.linspace(0, 2 * np.pi, 97)
    frame = 2.05 * squared(np.cos(q), 0.32)
    out.append(tube(metal, b.at(on((frame - 0.1) * k), 1.36 * squared(np.sin(q), 0.32), np.interp(frame, [-2.05, -1.2, 1.2, 1.21], [1.02, 1.02, 0.62, 0.52])), [[0, 0.5 * k, 0.42 * k]]))
    out.append(tube(metal, b.at(on(np.array([1.35, 0.9, 0.2, -0.8, -1.7, -2.45]) * k), 0, np.array([0.8, 1.12, 1.3, 1.32, 1.38, 1.3])), [[0, 0.34 * k, 0.3 * k], [0.6, 0.34 * k, 0.3 * k], [1, 0.2 * k, 0.18 * k]]))
    if "hole" in d:
        for at, wide in ((1.15 * k, 0.55 * k), *((h, 0.44 * k) for h in d.get("holes", []))):
            top = np.interp(at, x, up) + b.thick
            out.append(tube(d["hole"], [b.at(on(at), 0, top - 0.02), b.at(on(at), 0, top + 0.035)], [[0, wide, wide]]))
    if "keeper" in d:
        x = np.linspace(d["keeper"] - 0.6 * k, d["keeper"] + 0.6 * k, 14)
        out.append(b.strip(on(x), 1.13, 0.42))
        out += [net(b.material, [b.at(on(x), t + e, h) for e, h in ((-0.03, -0.2), (-0.03, 0.75), (0.03, 0.75), (0.03, -0.2))], False) for t in (-1.1, 1.1)]
    return out


class Put:
    def __init__(self, part: dict, folder: Path):
        self.file = thing.read(folder / Path(part["file"]).expanduser())
        z = unit(part["along"])
        x = np.array(part["face"], float) - z * (z @ np.array(part["face"], float))
        if np.linalg.norm(x) < 1e-6:
            raise GarmentError("face는 along과 나란할 수 없습니다.", "face")
        x = unit(x)
        self.r, self.o = np.stack([x, np.cross(z, x), z], 1), np.array(part["at"], float)

    def at(self, p) -> np.ndarray:
        return self.o + self.r @ np.asarray(p, float)

    def parts(self) -> list:
        return thing.placed(self.file, self.r, self.o, 1 / CM)


def strap(b: Band, to: Put, part: dict) -> list:
    """띠에서 매단 것까지 늘어진 가죽 끈과 그것을 박은 징."""
    a, p = -np.pi / 2 + np.radians(part["angle"]), np.array(part["at"], float)
    top = b.at(a, -0.2, b.thick + 0.13)
    end = min((to.at(p * [s, 1, 1]) for s in (1, -1)), key=lambda q: np.linalg.norm(q - top))
    away = unit((top - b.c) * [1, 1, 0])
    slack = part.get("out", 0.8)
    path = [top - away * 0.3 + [0, 0, 1.2], top, top * 0.62 + end * 0.38 + away * slack, top * 0.25 + end * 0.75 + away * slack * 0.8, end]
    out = [{"make": "sheet", "material": part["material"], "path": np.round(path, 3).tolist(), "size": [[0, part.get("wide", 2.2), part.get("thick", 0.3)]], "up": away.tolist()}]
    if "stud" in part:
        out.append(tube(part["stud"], [b.at(a, -0.2, b.thick + 0.08), b.at(a, -0.2, b.thick + 0.63)], [[0, 0.8, 0.8], [0.6, 0.8, 0.8], [1, 0.35, 0.35]]))
    return out


def limb(fig: Figure, a: np.ndarray, d: np.ndarray, long: float, reach: float, last: np.ndarray | None = None) -> np.ndarray:
    """두 관절 사이의 살. 곁에 닿은 다른 살은 겉을 따라 이어지지 않으므로 빠진다. last = 앞 관절. 깊이 굽혀 맞닿은 윗마디의 살을 뺀다."""
    out = []
    for v, t in fig.parts.values():
        v = v * CM
        s = (v - a) @ d
        far = np.linalg.norm(v - a - s[:, None] * d, axis=1)
        near = (far < reach) & (s > long * 0.1) & (s < long * 1.06)
        if last is not None:
            near &= beside(v, a, a + long * d) < beside(v, last, a)
        t = t[near[t].all(1)]
        if not len(t):
            continue
        on = np.zeros(len(v), bool)
        used = np.unique(t)
        on[used[np.argmin(far[used] + np.abs(s[used] - long / 2))]] = True
        while True:
            more = on.copy()
            more[t[on[t].any(1)]] = True
            if (more == on).all():
                break
            on = more
        out.append(v[on])
    if not out:
        raise GarmentError("두 관절 사이에 살이 없습니다.", "guard")
    return np.concatenate(out)


def guard(fig: Figure, part: dict) -> list:
    """팔다리를 감싼 가죽 통과 그것을 조인 띠."""
    a, e = (fig.joint(part[k]) * CM for k in ("from", "to"))
    long, d = np.linalg.norm(e - a), unit(e - a)
    chain = next((c for c in (fig.rig.get("tube", {}).get(k, []) for k in ("joints", "other")) if part["from"] in c[1:]), None)
    v = limb(fig, a, d, long, part.get("reach", 6.5), fig.joint(chain[chain.index(part["from"]) - 1]) * CM if chain else None)
    x = unit(np.cross(d, [0, 1.0, 0] if abs(d[1]) < 0.9 else [1.0, 0, 0]))
    y, s = np.cross(d, x), (v - a) @ d
    low, high = part.get("between", [0.3, 0.9])
    mid, wide = [], []
    ks = np.linspace(low, high, 30)
    for k in ks:
        p = v[np.abs(s - k * long) < 0.6] - a
        if len(p) < 12:
            raise GarmentError("보호대가 지날 자리에 살이 모자랍니다. between을 확인하십시오.", "guard")
        c, r = tape(np.stack([p @ x, p @ y], 1))
        mid.append(a + d * k * long + c[0] * x + c[1] * y)
        wide.append(r)
    mid, wide = np.array(mid), even(even(np.array(wide), 3, 0, "edge"), 10, 1, "wrap")
    spoke = np.cos(AROUND)[:, None] * x + np.sin(AROUND)[:, None] * y

    def shell(i0, i1, gap, thick, material, edge):
        at = np.r_[i0, i0, np.linspace(i0 + edge, i1 - edge, max(int((i1 - i0) * 1.5), 6)), i1, i1]
        i = np.clip(at.astype(int), 0, len(ks) - 2)
        f = (at - i)[:, None]
        up = np.full(len(at), gap + thick)
        up[[0, -1]], up[[1, -2]] = gap - 0.3, gap + thick * 0.45
        r = wide[i] * (1 - f) + wide[i + 1] * f + up[:, None]
        return net(material, (mid[i] * (1 - f) + mid[i + 1] * f)[:, None] + r[..., None] * spoke)

    gap, thick, out = part.get("gap", 0.12), part.get("thick", 0.28), []
    out.append(shell(0, 29, gap, thick, part["material"], 0.4))
    for k in part.get("straps", []):
        out.append(shell(max(29 * k - 1.5, 0), min(29 * k + 1.5, 29), gap + thick, 0.24, part.get("strap", part["material"]), 0.25))
    return out


def check(d, where: str) -> dict:
    if not isinstance(d, dict) or d.get("format") != FORMAT:
        raise GarmentError(f"format은 {FORMAT!r}이어야 합니다.", where)
    known(d, {"format", "rig", "materials", "parts", "note"}, where)
    need(d, ("rig", "materials", "parts"), where)
    for i, p in enumerate(d["parts"]):
        at, what = f"parts[{i}]", p.get("make") if isinstance(p, dict) else None
        if what not in MAKES:
            raise GarmentError(f"make는 {', '.join(MAKES)} 가운데 하나여야 합니다.", at)
        known(p, MAKES[what] | {"make", "name", "material", "note"}, at)
        need(p, NEED[what], at)
        if "buckle" in p:
            known(p["buckle"], BUCKLE, f"{at}.buckle")
            need(p["buckle"], ("material",), f"{at}.buckle")
    return d


def gear(path, body, over: list = ()) -> tuple[dict, dict]:
    """(사물 파일의 내용, 잰 값)."""
    path = Path(path)
    d = check(read_json(path), path.name)
    fig = Figure(body, read_json(path.parent / Path(d["rig"]).expanduser()))
    skins = [z[k].reshape(-1, 3)[::5] for z in map(open_, over) for k in z if k.startswith("tri:")]
    cloth = np.concatenate(skins).astype(float) * CM if skins else np.zeros((0, 3))
    bands, puts, parts, materials, made = {}, {}, [], dict(d["materials"]), []
    find = lambda kind, name, where: kind[name] if name in kind else (_ for _ in ()).throw(GarmentError(f"앞에 지은 것 가운데 {name!r}이 없습니다.", where))
    with ThreadPoolExecutor() as pool:                                                      # 장화는 천 셈이 길어 두 짝을 함께 짓는다
        boots = dict(zip(ids := [i for i, p in enumerate(d["parts"]) if p["make"] == "boot"], pool.map(lambda i: boot(fig, d["parts"][i]), ids)))
    for i, p in enumerate(d["parts"]):
        where, n = f"parts[{i}]", len(parts)
        if p["make"] == "band":
            b = Band(cloth, p, where)
            bands[p.get("name", str(i))] = b
            parts += [b.strip(np.linspace(-np.pi, np.pi, 361)), *(buckle(b, p["buckle"]) if "buckle" in p else [])]
        elif p["make"] == "put":
            q = puts[p.get("name", str(i))] = Put(p, path.parent)
            parts += q.parts()
            materials = {**q.file.get("materials", {}), **materials}
        elif p["make"] == "hang":
            parts += strap(find(bands, p["from"], where), find(puts, p["to"], where), p)
        else:
            parts += boots[i] if i in boots else guard(fig, p)
        made.append({"make": p["make"], "name": p.get("name", str(i)), "parts": len(parts) - n})
    if lost := sorted({p["material"] for p in parts} - set(materials)):
        raise GarmentError(f"materials에 없는 재질: {', '.join(lost)}", "materials")
    return {"format": thing.FORMAT, "unit": 1 / CM, "materials": materials, "parts": parts}, {"made": made}
