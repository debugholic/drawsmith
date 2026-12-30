"""머리카락을 다발의 길(획)로 긋는다 (ARCHITECTURE.md D-33). 파일 `drawsmith.locks/1`:

    {"format": "drawsmith.locks/1", "center": [0, 6.7, 0.03],
     "line": [[0, 14], [45, -3], [90, -21], [180, -62]],
     "strokes": [{"path": [[22, 16, 0], [18, 27, 2.1], [0, 36, 3.3], [-42, 20, 1.5]], "wide": 1.2, "tight": 1}],
     "wind": [-1, 0.35, 0.3], "wet": 0}

path의 점 = [옆으로 돈 각, 위로 오른 각, 살에서 뜬 높이(cm)]. 각은 center(메시 좌표)에서 본 방향(도)이고 옆 0은 앞, 90은 몸의 왼쪽, 위 90은 꼭대기다.
획을 하나씩 긋지 않고 흐름의 값만 적을 수도 있다(D-52). 흐름에서 나온 획 뒤에 strokes의 획을 잇는다:

    "flow": {"from": [165, 62], "ways": [{"at": [0, 25], "to": [-1, 0, 0], "pull": 1.5}],
             "size": [[0, 18, 4.4, 2.0], [0, 45, 7, 1.8], [90, 5, 2.4, 0.8], [180, -20, 3, 1]]}

line은 털이 나기 시작하는 선으로, 옆 0에서 180까지 적으면 양쪽에 같이 쓴다. 수염은 line을 아래 끝, under를 위 끝으로 적고, 입술처럼 비울 자리를 holes에 [옆, 위, 옆 반폭, 위 반폭]으로 적는다(D-53). 여기서는 단위 cm, 장면 좌표(x 오른쪽, y 뒤, z 위)로 셈한다.
"""
from __future__ import annotations

import numpy as np

from .engine import LightError, Points
from .face import curve
from .hair import segments
from .shape import unit
from .skin import noise, ramp

FORMAT = "drawsmith.locks/1"
LOOK = {"seed": 3, "density": 200, "thick": 0.0048, "ragged": 0.55, "sparse": 0.7, "uneven": 0.1, "thin": 0.18, "loose": 0.12, "frizz": 0.03, "fly": 0.014,
        "bundles": [[1.5, 0.5, 0.07], [0.55, 0.7, 0.07], [0.18, 0.55, 0.04]], "ring": [0.8, 2.7], "swell": 13, "wind": [0, 0, 0], "wet": 0,
        "solid": 0, "broad": 0.16, "full": 0.4, "blunt": 0}
"""기본값. density = 1㎠에 난 올, thick = 올의 반지름(cm), ragged = 털이 나는 선의 들쭉날쭉함(cm), sparse = 그 선에서 안으로 들어오며 숱이 다 차는 데까지의 거리(cm). 작으면 가발처럼 끊긴다, uneven = 길이의 고르지 않음, thin = 솎아 짧은 올의 비율,
loose = 다발을 따르지 않는 올의 비율, frizz = 잔 흔들림, fly = 튀는 올의 비율, bundles = 다발의 크기마다 [크기 cm, 모이는 세기, 끝이 비끼는 정도],
ring = 감기는 다발의 [크기 cm, 한 바퀴의 길이 cm], swell = 굵은 물결 하나의 길이(cm), wind = 바람이 부는 쪽과 세기(장면 좌표), wet = 젖은 정도(0~1).
solid = 1㎠에 난 납작하고 끝이 뾰족한 가닥(D-51). 올처럼 같은 길을 따라 나고 같은 다발로 모이되 부피가 있다. 올(density)은 이와 따로 나므로 잔털만 남기려면 낮게 적는다,
broad = 가닥의 반폭(cm). 가닥마다 절반에서 두 배 남짓까지 다르다, full = 반폭에 대한 두께,
blunt = 가닥이 끝까지 제 폭을 지키는 정도(0~1). 0이면 길이의 1/4부터 가늘어지고, 1에 가까우면 단발처럼 끝을 한 번에 자른 모양이 된다. 가장자리에 난 가닥도 그만큼 덜 짧아진다."""
STROKE = {"wide": 1.0, "tight": 0.6, "curl": 0.0, "fill": 1.0, "hang": 0.0, "wave": 0.0, "fore": 0.0, "tie": 0, "alone": 0}
"""획의 기본값. wide = 맡는 자리의 넓이, tight = 다발이 모인 정도, curl = 감기는 반지름(cm),
fill = 그 자리에 나는 올의 비율(0~1, 바싹 친 옆은 1보다 작게 적으면 살이 비친다),
hang = 길이 끝난 뒤 제 무게로 늘어지는 길이(cm), wave = 굵은 물결의 폭(cm),
fore = 늘어지는 몫이 앞으로 쏠리는 정도(1cm 내려갈 때 cm, 음수면 뒤로), tie = 묶이는 매듭(ties)의 차례(1부터, 0이면 묶지 않는다),
alone = 1이면 이웃한 획과 길을 섞지 않는다. 뒤로 넘긴 결의 앞에 몇 가닥 내릴 때처럼 둘레와 맞서는 다발에 쓴다."""
TIE = {"wide": 0.95, "tail": 26.0, "full": 1.9, "bend": 5.0, "roll": 0.0}
"""매듭의 기본값. wide = 끈으로 조인 자리의 반지름(cm), tail = 매듭 뒤의 길이(cm), full = 꼬리가 가장 부푼 반지름(cm),
bend = 서 있던 꼬리가 아래로 꺾이는 거리(cm), roll = 꼬리를 말아 올리는 반지름(cm, 0이면 늘어뜨린다). at은 매듭의 자리로 길의 점과 같고, out은 꼬리가 나가는 쪽 [옆, 위]이다."""
FLOW = {"fall": 1.6, "ways": [], "gap": 11.0, "wide": 1.0, "tight": 1.5}
"""흐름의 기본값. from = 가마의 자리 [옆, 위]. 결은 여기서 사방으로 퍼져 나간다, fall = 옆과 뒤로 내려갈수록 아래로 처지는 세기,
size = [옆, 위, 길이 cm, 뜬 높이 cm]나 [..., 그 뒤로 늘어지는 길이 cm]를 몇 자리에만 적으면 그 사이는 저절로 이어진다(옆을 모두 0 이상으로 적으면 양쪽에 같이 쓴다),
ways = 가마와 다르게 쓸리는 자리마다 WAY, gap = 획 사이의 간격(도), wide와 tight는 획의 것과 같다."""
WAY = {"pull": 1.0, "reach": 40.0}
"""쓸리는 자리의 기본값. at = 자리 [옆, 위], to = 쓸리는 쪽(장면 좌표), pull = 가마에서 퍼지는 힘에 견준 세기, reach = 미치는 넓이(도), both = 참이면 반대쪽에도 뒤집어 쓴다."""
SKULL = 9.5                              # 흐름을 따라가는 길이를 각으로 바꿀 때의 반지름(cm)
KEYS = {"format", "center", "line", "under", "holes", "strokes", "ties", "flow"} | set(LOOK)
SHADES = (0.34, 0.33, 0.21, 0.12)        # 올의 짙기 넷(lock0~lock3)이 나뉘는 비율
BAND = "band"                            # 머리를 묶는 끈의 재질
BARE = "scalp"                           # 올 밑에 비치는 바탕의 재질
TRESS = 16, 6, 2                         # 부피가 있는 가닥의 마디 수와 둘레의 칸(겉, 안)
GUIDES, BEND = 2600, 3.0                 # 길잡이의 수, 늘어지기 시작할 때 꺾이는 거리(cm)


def check(d, where: str) -> dict:
    """파일의 잘못을 자리와 함께 알리고 기본값을 채운다."""
    def number(v, many, at, low=-np.inf, high=np.inf):
        try:
            a = np.array(v, float)
        except (TypeError, ValueError):
            a = np.array([np.nan])
        if a.shape != many or not np.isfinite(a).all() or (a < low).any() or (a > high).any():
            raise LightError("수의 개수나 크기가 맞지 않습니다.", f"{where}.{at}")
        return a

    if not isinstance(d, dict) or d.get("format") != FORMAT:
        raise LightError(f"format은 {FORMAT!r}이어야 합니다.", where)
    if lost := sorted(set(d) - KEYS):
        raise LightError(f"모르는 항목: {', '.join(lost)}", where)
    for k in ("center", "line", *(() if "flow" in d else ("strokes",))):
        if not isinstance(d.get(k), list) or not d[k]:
            raise LightError("필요한 항목이 없습니다.", f"{where}.{k}")
    number(d["center"], (3,), "center")
    line = number(d["line"], (len(d["line"]), 2), "line")
    if len(line) < 2 or (np.diff(line[:, 0]) <= 0).any() or line[0, 0] < -180 or line[-1, 0] > 180:
        raise LightError("line은 옆으로 돈 각이 커지는 차례로 두 점 넘게 적습니다.", f"{where}.line")
    out = {**LOOK, "strokes": [], "holes": [], **d}
    if "under" in d:
        number(d["under"], (len(d["under"]) if isinstance(d["under"], list) else 0, 2), "under")
        top = np.array(d["under"], float)
        if len(top) < 2 or (np.diff(top[:, 0]) <= 0).any() or (top[0, 0] >= 0) != (line[0, 0] >= 0):
            raise LightError("under는 line처럼 옆으로 돈 각이 커지는 차례로 두 점 넘게 적습니다.", f"{where}.under")
    if not isinstance(out["holes"], list):
        raise LightError("비울 자리는 목록으로 적습니다.", f"{where}.holes")
    for i, h in enumerate(out["holes"]):
        number(h, (4,), f"holes[{i}]"), number(h[2:], (2,), f"holes[{i}]", 1)
    if not isinstance(out["strokes"], list):
        raise LightError("획은 목록으로 적습니다.", f"{where}.strokes")
    for k, v in LOOK.items():
        if k != "bundles":
            number(out[k], np.shape(v), k, *((-np.inf,) if k == "wind" else (0.01,) if k in ("ring", "swell") else (0, 1) if k in ("wet", "thin", "loose", "fly", "blunt") else (1e-4,) if k in ("density", "thick") else (0,)))
    if out["bundles"]:
        number([b[:1] if isinstance(b, list) else b for b in out["bundles"]], (len(out["bundles"]), 1), "bundles", 0.02)
        number(out["bundles"], (len(out["bundles"]), 3), "bundles", 0)
    for i, s in enumerate(out["strokes"]):
        at = f"strokes[{i}]"
        if not isinstance(s, dict) or not isinstance(s.get("path"), list) or (lost := set(s) - {"path", "both"} - set(STROKE)):
            raise LightError(f"획에 적을 수 있는 항목: path, both, {', '.join(STROKE)}", f"{where}.{at}")
        if len(s["path"]) < 2:
            raise LightError("길에는 점이 둘 넘게 있어야 합니다.", f"{where}.{at}.path")
        number(s["path"], (len(s["path"]), 3), f"{at}.path")
        for k, v in STROKE.items():
            number(s.get(k, v), (), f"{at}.{k}", 0.01 if k == "wide" else -np.inf if k == "fore" else 0, 1 if k == "fill" else np.inf)
    out["ties"] = []
    for i, t in enumerate(d.get("ties", [])):
        at = f"ties[{i}]"
        if not isinstance(t, dict) or "at" not in t or set(t) - {"at", "out"} - set(TIE):
            raise LightError(f"매듭에 적을 수 있는 항목: at, out, {', '.join(TIE)}", f"{where}.{at}")
        t = {**TIE, "out": t["at"][:2] if isinstance(t["at"], list) else None, **t}
        number(t["at"], (3,), f"{at}.at"), number(t["out"], (2,), f"{at}.out")
        for k in TIE:
            number(t[k], (), f"{at}.{k}", 0 if k == "roll" else 0.1)
        out["ties"].append(t)
    for i, s in enumerate(out["strokes"]):
        if s.get("tie", 0) not in range(len(out["ties"]) + 1):
            raise LightError("tie는 ties의 차례(1부터)로 적습니다.", f"{where}.strokes[{i}].tie")
    if "flow" in d:
        out["strokes"] = flowing(spelled(d["flow"], number, where), out, int(out["seed"])) + out["strokes"]
    return out


def spelled(f, number, where: str) -> dict:
    """흐름의 잘못을 알리고 기본값을 채운다."""
    if not isinstance(f, dict) or not {"from", "size"} <= set(f) or set(f) - {"from", "size"} - set(FLOW):
        raise LightError(f"흐름에는 from과 size가 있어야 하고, 더 적을 수 있는 항목: {', '.join(FLOW)}", f"{where}.flow")
    f = {**FLOW, **f}
    number(f["from"], (2,), "flow.from")
    if not isinstance(f["size"], list) or not isinstance(f["ways"], list) or not f["size"]:
        raise LightError("size와 ways는 목록으로 적습니다.", f"{where}.flow")
    size = number(f["size"], (len(f["size"]), 5 if len(f["size"][0]) == 5 else 4), "flow.size")
    number(size[:, 2], (len(size),), "flow.size", 0.1), number(size[:, 3:], size[:, 3:].shape, "flow.size", 0)
    for k, low in (("fall", 0), ("gap", 3), ("wide", 0.01), ("tight", 0)):
        number(f[k], (), f"flow.{k}", low)
    ways = []
    for i, v in enumerate(f["ways"]):
        at = f"flow.ways[{i}]"
        if not isinstance(v, dict) or not {"at", "to"} <= set(v) or set(v) - {"at", "to", "both"} - set(WAY):
            raise LightError(f"쓸리는 자리에는 at과 to가 있어야 하고, 더 적을 수 있는 항목: both, {', '.join(WAY)}", f"{where}.{at}")
        v = {**WAY, **v}
        number(v["at"], (2,), f"{at}.at"), number(v["to"], (3,), f"{at}.to"), number(v["pull"], (), f"{at}.pull", 0), number(v["reach"], (), f"{at}.reach", 1)
        ways += [v] + [{**v, "at": [-v["at"][0], v["at"][1]], "to": [-v["to"][0], *v["to"][1:]]}] * bool(v.get("both"))
    return {**f, "ways": ways, "size": np.r_[size, size * [-1, *[1] * (size.shape[1] - 1)]] if (size[:, 0] >= 0).all() else size}


def grown(d: dict, around, up, slack: float = 0.0) -> np.ndarray:
    """그 각의 자리에 털이 나는가. slack(도)만큼 밖까지 난다고 본다."""
    line = np.array(d["line"], float)
    side = np.abs(around) if line[0, 0] >= 0 else around
    here = up > np.interp(side, *line.T) - slack
    if "under" in d:
        here &= up < np.interp(side, *np.array(d["under"], float).T) + slack
    for x, y, wide, high in d.get("holes", ()):
        here &= ((around - x) / wide) ** 2 + ((up - y) / high) ** 2 > 1
    return here


def flowing(f: dict, d: dict, seed: int) -> list[dict]:
    """흐름 → 획. 털이 나는 자리에 뿌리를 고르게 놓고, 저마다 결을 따라 제 길이만큼 걸어간 길을 획으로 삼는다."""
    r, down = np.random.default_rng(seed + 7), np.array([0, 0, -1.0])
    many = int(4 * np.pi / np.radians(f["gap"]) ** 2)
    k = np.arange(many) + .5                                                             # 고른 자리: 황금각으로 도는 나선
    up, around = np.degrees(np.arcsin(1 - 2 * k / many)), (k * 137.50776 + 180) % 360 - 180
    around, up = around + r.normal(0, f["gap"] * .12, many), np.clip(up + r.normal(0, f["gap"] * .12, many), -89, 89)
    here = grown(d, around, up, f["gap"] * .4)
    p, crown = toward(around[here], up[here]), toward(*np.array(f["from"], float))

    def flat(v, p):
        return v - p * (v * p).sum(-1, keepdims=True)

    def near(at, p):
        return np.degrees(np.arccos(np.clip(p @ toward(at[..., 0], at[..., 1]).T, -1, 1)))

    def ahead(p):
        high = np.degrees(np.arcsin(np.clip(p[:, 2:], -1, 1)))
        v = unit(flat(p - crown, p) + 1e-9) + flat(down, p) * f["fall"] * (1 - ramp(high, 5, 45))
        for w in f["ways"]:
            v = v + unit(np.array(w["to"], float)) * w["pull"] * np.exp(-(near(np.array([w["at"]], float), p) / w["reach"]) ** 2)
        return unit(flat(v, p) + 1e-9)

    w = (near(f["size"][:, :2], p) + 4) ** -3.0
    long, high, *hang = (w @ f["size"][:, 2:] / w.sum(1, keepdims=True)).T
    long, high = np.array([long, high]) * np.clip(r.normal(1, .06, (2, len(p))), .85, 1.15)
    path = []
    for t in np.linspace(0, 1, 5):
        rise = high * np.sin(np.pi * min(t * .8, .5)) ** .8 * (1 - .35 * ramp(np.array(t), .6, 1))      # 뿌리에서 솟았다가 끝에서 조금 내려앉는다
        path.append(np.c_[np.degrees(np.arctan2(p[:, 0], -p[:, 1])), np.degrees(np.arcsin(np.clip(p[:, 2], -1, 1))), rise])
        for _ in range(6):
            p = unit(p + ahead(p) * (long / 24 / (SKULL + high))[:, None])
    more = [{"hang": float(h)} for h in hang[0]] if hang else [{}] * len(p)
    return [{"path": q.tolist(), "wide": f["wide"], "tight": f["tight"], **m} for q, m in zip(np.stack(path, 1), more)]


def toward(around, up) -> np.ndarray:
    a, b = np.radians(around), np.radians(up)
    return np.stack([np.sin(a) * np.cos(b), -np.cos(a) * np.cos(b), np.sin(b)], -1)


def carried(a, b, x):
    """a쪽을 b쪽으로 옮기는 가장 작은 회전을 길 x(n, k, 3)에 준다."""
    v, c = np.cross(a, b)[:, None], (a * b).sum(1)[:, None, None]
    return x * c + np.cross(np.broadcast_to(v, x.shape), x) + v * (v * x).sum(-1, keepdims=True) / np.maximum(1 + c, 1e-3)


def alike(path, j):
    """길 j(n, k)가 저마다 첫째 길과 얼마나 같은 머리인지(n, k). 맞서는 쪽으로 가거나 길이가 크게 다르면 0에 가깝다.

    쪽은 뿌리에서 4.5cm쯤 간 자리에서 본다. 긴 머리를 더 멀리서 보면 모두 아래로 늘어져 가르마의 양쪽이 같아 보인다."""
    long = np.linalg.norm(np.diff(path, axis=1), axis=2).sum(1)
    k = np.clip((4.5 / np.maximum(long, 1e-6) * (path.shape[1] - 1)).round().astype(int), 1, path.shape[1] // 3)
    head, a, b = unit(path[np.arange(len(path)), k]), long[j], long[j[:, :1]]
    return .001 + ramp((head[j] * head[j[:, :1]]).sum(2), 0, .7) * ramp(np.minimum(a, b) / np.maximum(np.maximum(a, b), 1e-6), .35, .6)


def along(path, share):
    """길마다(n, k, 3) 앞에서부터 share(n, m, 0~1)만큼 간 자리."""
    f = share * (path.shape[1] - 1)
    i = np.minimum(f.astype(int), path.shape[1] - 2)
    t, row = (f - i)[..., None], np.arange(len(path))[:, None]
    return path[row, i] * (1 - t) + path[row, i + 1] * t


class Locks:
    """p, n, q = 살의 꼭짓점, 방향, 네모. middle = 각을 재는 가운데(장면 좌표 cm)."""

    def __init__(self, p, n, q, middle, d: dict):
        self.r, self.p, self.n, self.q, self.d = np.random.default_rng(int(d["seed"])), p, n, q, d
        self.skin, self.middle = Points(p), np.asarray(middle, float)
        way = p - self.middle
        self.far = np.linalg.norm(way, axis=1)
        high = p[:, 2] > self.middle[2]
        if not high.any():
            raise LightError("center가 메시보다 위에 있습니다.", "locks.center")
        self.lengthy = max(s.get("hang", 0) for s in d["strokes"]) > 12
        self.steps = 48 if self.lengthy else 24                                          # 길잡이의 마디. 긴 머리를 성기게 끊으면 둥근 정수리를 가로질러 살에 묻힌다
        self.near = np.where(self.far < 1.8 * np.median(self.far[high]))[0]              # 몸 전체가 든 메시에서 먼 살은 뺀다
        if "under" in d:
            self.near = self.outer(way)
        self.ways = Points(unit(way[self.near]))
        self.inside, self.drawn = self._inside(way), None
        a = p[q]
        area = .5 * np.linalg.norm(np.cross(a[:, 2] - a[:, 0], a[:, 3] - a[:, 1]), axis=1)
        self.fill = self._fill()
        self.weight = area * ramp(self.inside[q].mean(1), -.2, max(self.d["sparse"], -.1)) * self.fill[q].mean(1)
        self.total = self.weight.sum()
        if self.total <= 0:
            raise LightError("line 위에 살이 없습니다. center와 line을 살펴 주십시오.", "locks.line")

    def outer(self, way):
        """가운데에서 볼 때 가장 바깥에 있는 살. 입안과 이처럼 안에 든 겉에 수염이 심기면 획의 길이 안팎을 오가며 꺾인다."""
        to, far = unit(way[self.near]), self.far[self.near]
        around, up = np.degrees(np.arctan2(to[:, 0], -to[:, 1])), np.degrees(np.arcsin(np.clip(to[:, 2], -1, 1)))
        here = grown(self.d, around, up)
        close = far < 1.4 * np.percentile(far[here] if here.any() else far, 75)                  # 턱 너머의 어깨도 뺀다
        step = max(2, 2.5 * np.sqrt(41253 / len(to)))                                    # 칸마다 가장 먼 살. 성긴 메시에서는 칸을 키워 겉의 점이 하나는 들게 한다
        cell = ((around + 180) // step).astype(int) * 100 + ((up + 90) // step).astype(int)
        most = np.zeros(cell.max() + 1)
        np.maximum.at(most, cell[close], far[close])
        return self.near[close & (far > most[cell] - 1) & ((to * self.n[self.near]).sum(1) > 0)]

    def _inside(self, way):
        """꼭짓점마다 털이 나는 자리의 가장자리에서 안쪽으로 들어온 거리(cm). 밖은 음수."""
        line = np.array(self.d["line"], float)
        around, up = np.degrees(np.arctan2(way[:, 0], -way[:, 1])), np.degrees(np.arcsin(np.clip(way[:, 2] / np.maximum(self.far, 1e-9), -1, 1)))
        both = line[0, 0] >= 0
        a, t = np.linspace(*((0, 180) if both else (-180, 180)), 400), np.linspace(0, 2 * np.pi, 120)
        rims = [np.interp(np.abs(a) if both else a, *np.array(self.d[k], float).T) for k in ("line", "under") if k in self.d]
        rims = [np.c_[a, v][rims[0] < rims[-1] if len(rims) > 1 else slice(None)] for v in rims]    # 두 선이 엇갈려 털이 없는 쪽은 가장자리가 아니다
        rims += [np.c_[x + wide * np.cos(t), y + high * np.sin(t)] for x, y, wide, high in self.d.get("holes", ())]
        edge = self.place(np.pad(np.concatenate(rims), ((0, 0), (0, 1)))) - self.middle * [1, 0, 0]
        q = np.c_[np.where(both, np.abs(self.p[:, 0] - self.middle[0]), self.p[:, 0] - self.middle[0]), self.p[:, 1:]]
        away = Points(np.c_[np.abs(edge[:, 0]) if both else edge[:, 0], edge[:, 1:]]).near(q)[0]
        reach = np.zeros(len(self.p), bool)
        reach[self.near] = True
        h = np.where(grown(self.d, around, up) & reach, away, -away)
        return h + self.d["ragged"] * (.5 * noise(self.p * 1.1, 1, 61) + .32 * noise(self.p * 3.1, 1, 62)) * (np.abs(h) < 3)

    def _fill(self):
        """꼭짓점마다 올이 나는 비율: 가까운 획의 fill을 섞는다."""
        if all(s.get("fill", 1) == 1 for s in self.d["strokes"]):
            return np.ones(len(self.p))
        root, *_, how = self.strokes()
        far, j = Points(root).near(self.p, min(4, len(root)))
        w = (far.reshape(len(self.p), -1) + .4) ** -4.0
        return (w * how["fill"][j.reshape(len(self.p), -1)]).sum(1) / w.sum(1)

    def place(self, path):
        """[옆, 위, 높이]의 점들 → 자리."""
        way = toward(path[:, 0], path[:, 1])
        return self.middle + way * (self.far[self.near[self.ways.near(way)[1]]] + path[:, 2])[:, None]

    def drop(self, many):
        """털이 나는 살에 뿌리를 뿌린다. (자리, 방향, 안쪽 거리)"""
        i, (u, v) = self.r.choice(len(self.q), many, p=self.weight / self.total), self.r.random((2, many, 1))

        def lay(c):
            c = c[self.q[i]]
            return (c[:, 0] * (1 - u) + c[:, 1] * u) * (1 - v) + (c[:, 3] * (1 - u) + c[:, 2] * u) * v
        return lay(self.p), unit(lay(self.n)), lay(self.inside[:, None])[:, 0]

    def above(self, x):
        """점마다 (가장 가까운 살의 번호, 살에서 뜬 높이)."""
        i = self.skin.near(x)[1]
        return i, ((x - self.p[i]) * self.n[i]).sum(1)

    def bare(self):
        """올 밑에 비치는 바탕: 꼭짓점을 조금 띄운 자리와, 0.5를 넘으면 덮을 값."""
        return self.p + self.n * (.01 + .03 * ramp(self.inside, .2, 1.))[:, None], np.minimum(self.inside - 1.2 + 1.1 * self.d["wet"], self.fill * 2 - 1.3)

    # ---------- 획 → 길잡이
    def strokes(self):
        """획마다 뿌리, 뿌리의 방향, 뿌리에서 잰 길(머리를 감싸는 몫과 늘어지는 몫), 길이와 성질."""
        if self.drawn:
            return self.drawn
        want = [(s, flip) for s in self.d["strokes"] for flip in ((1, -1) if s.get("both") else (1,))]
        # 살을 찾는 일은 획마다 하지 않고 한꺼번에 한다. 촘촘한 메시에서는 한 번 찾을 때마다 0.1초가 든다
        place = np.split(self.place(np.concatenate([np.array(s["path"], float) * [flip, 1, 1] for s, flip in want])), np.cumsum([len(s["path"]) for s, _ in want])[:-1])
        near = self.skin.near(np.array([w[0] for w in place]))[1]
        root, nrm, path, fall, length = [], [], [], [], []
        for (s, _), w, i in zip(want, place, near):
            fine = curve(w if len(w) > 2 else [w[0], w.mean(0), w[1]], 60)
            far = np.r_[0, np.cumsum(np.linalg.norm(np.diff(fine, axis=0), axis=1))]
            end, long = far[-1], far[-1] + s.get("hang", 0)
            at = np.linspace(0, long, self.steps)
            ahead, more = unit(fine[-1:] - fine[-6:-5])[0], np.maximum(at - end, 0)[:, None]
            slow = min(BEND, .5 * end) if "under" in self.d else BEND                       # 수염은 길이 짧아 살에서 벗어나자마자 처진다
            bend = slow * (1 - np.exp(-more / slow))                                     # 가던 쪽을 이만큼 이어 가다 아래로 꺾인다
            root.append(self.p[i]), nrm.append(self.n[i]), length.append(long)
            path.append(np.stack([np.interp(at, far, fine[:, k]) for k in range(3)], -1) - fine[0])
            fall.append(ahead * bend - (more - bend) * [0, s.get("fore", 0), 1])
        self.want, self.knots = want, np.array([s.get("tie", 0) for s, _ in want], int)
        self.drawn = np.array(root), np.array(nrm), np.array(path), np.array(fall), np.array(length), {k: np.array([s.get(k, v) for s, _ in want], float) for k, v in STROKE.items()}
        return self.drawn

    def guides(self):
        """길잡이: 가까운 획 넷의 길을 제 뿌리로 옮겨 섞고, 바람과 물기로 휜다. (뿌리, 뿌리에서 잰 길, 맡은 획, 모인 정도, 감기는 정도)"""
        d, r = self.d, self.r
        root, nrm, path, fall, length, how = self.strokes()
        g, gn, _ = self.drop(GUIDES)
        far, j = Points(root).near(g + r.normal(0, .12, g.shape), min(4, len(root)))
        far, j = far.reshape(GUIDES, -1), j.reshape(GUIDES, -1)
        w = (far / np.sqrt(how["wide"][j]) + .25) ** -6.0
        w *= alike(path + fall, j)                                                       # 가르마의 양쪽을 섞으면 납작해지고, 앞머리와 긴 머리를 섞으면 눈 위로 샌다
        w[:, 1:] *= 1 - np.maximum(how["alone"][j[:, :1]], how["alone"][j[:, 1:]])
        w /= w.sum(1, keepdims=True)
        # 머리를 감싸는 몫만 뿌리의 방향에 맞춰 돌린다. 늘어지는 몫까지 돌리면 긴 머리가 종 모양으로 벌어진다
        way = sum(w[:, k, None, None] * (carried(nrm[j[:, k]], gn, path[j[:, k]]) + fall[j[:, k]]) for k in range(j.shape[1]))
        wide = (w * how["wave"][j]).sum(1)
        if wide.max() > 0:
            way = way + self.swell(g, way, wide)
        step = np.diff(way, axis=1)
        size = np.linalg.norm(step, axis=2)
        want = (w * length[j]).sum(1) * (1 + 2 * d["uneven"] * noise(g * .6, 1, 5))
        size *= (want / np.maximum(size.sum(1), 1e-6))[:, None]
        # 긴 끝일수록 바람과 무게를 많이 받는다
        u, give, wet = np.linspace(0, 1, self.steps - 1)[None, :, None], np.clip(want / 8, .25, 1.4)[:, None, None], d["wet"]
        wind = np.array(d["wind"], float)
        blow = wind * (1 + .55 * noise(g * .35, 1, 41))[:, None] + np.linalg.norm(wind) * .18 * np.stack([noise(g * .5, 1, s) for s in (51, 52, 53)], 1)
        step = unit(unit(step) + blow[:, None] * u ** .8 * give)
        step = unit(step + np.array([0, 0, -.75 * wet]) * u * give) * size[..., None]
        flat, bed, x, out = 1 - .65 * wet, .26 + .16 * noise(g * .9, 1, 8), g, [g]
        far = np.cumsum(size, 1)
        low = bed[:, None] * ramp(far / np.minimum(want * .25, 2.5)[:, None], 0, 1) * np.clip(want / 5, .2, 1)[:, None] * flat + .04    # 이보다 낮게는 눕지 않는다
        for k in range(self.steps - 1):
            x = x + step[:, k]
            i, high = self.above(x)
            least = low[:, k]
            if self.lengthy and (hit := (high < least) & (high > -4)).any():             # 어깨에 닿으면 멈추지 않고 겉을 타고 미끄러진다
                way = step[hit, k] - self.n[i[hit]] * np.minimum((step[hit, k] * self.n[i[hit]]).sum(1), 0)[:, None]
                x[hit] = out[-1][hit] + unit(way + 1e-9) * size[hit, k][:, None]
                i, high = self.above(x)
            x = x + self.n[i] * (np.maximum(least - high, 0) * (np.abs(high) < 4) - np.maximum(high - least, 0) * (high < 3) * wet * .16)[:, None]
            out.append(x)
        way = np.stack(out, 1)
        for _ in range(5):
            way[:, 1:-1] = .5 * way[:, 1:-1] + .25 * (way[:, :-2] + way[:, 2:])
        x = way[:, 1:].reshape(-1, 3)                                                    # 고르면서 살로 가라앉은 자리를 다시 띄운다
        i, high = self.above(x)
        way[:, 1:] = (x + self.n[i] * (np.maximum(low.ravel() - high, 0) * (np.abs(high) < 4))[:, None]).reshape(way[:, 1:].shape)
        return g, way - g[:, None], j[:, 0], (w * how["tight"][j]).sum(1), (w * how["curl"][j]).sum(1)

    def swell(self, g, way, wide):
        """굵은 물결. 올이 아니라 길잡이를 굽혀, 이웃한 다발이 함께 넘실거린다. 뿌리에서 멀수록 크다."""
        far = np.concatenate([np.zeros((len(way), 1)), np.cumsum(np.linalg.norm(np.diff(way, axis=1), axis=2), 1)], 1)
        out = unit((g - self.middle) * [1, 1, 0])
        turn = 2 * np.pi * far / (self.d["swell"] * (1 + .25 * noise(g * .3, 1, 31)))[:, None] + 2.2 * noise(g * .28, 1, 32)[:, None]
        big = wide[:, None] * ramp(far, 3, 16)
        return out[:, None] * (big * (.6 + np.sin(turn)))[..., None] + np.cross([0, 0, 1], out)[:, None] * (big * .7 * np.cos(turn))[..., None]

    # ---------- 길잡이 → 올
    def lines(self, many: int, steps: int = 0) -> tuple:
        """올 many개의 길(many, 마디, 3), 마디의 자리(0~1), 가장자리에 난 정도, 묶이는 매듭의 차례. steps = 마디 수. 0이면 길이에 맞춘다."""
        d, r = self.d, self.r
        g, way, main, tight, curl = self.guides()
        root, nrm, depth = self.drop(many)
        far, j = Points(g).near(root + r.normal(0, .07, root.shape), 6)
        w = (far + .1) ** -2.0 * np.where(main[j] == main[j[:, :1]], 1, .12)             # 다른 획의 길잡이는 조금만 섞어 갈라진 자리를 살린다
        w *= alike(way, j)
        apart = self.strokes()[-1]["alone"][main[j]]
        w *= np.where(main[j] == main[j[:, :1]], 1, 1 - np.maximum(apart, apart[:, :1]))
        w /= w.sum(1, keepdims=True)
        rim = 1 - ramp(depth, -.1, .55)                                                  # 가장자리일수록 짧고 가늘다
        even = 1 - d["blunt"]                                                            # 한 번에 자른 끝에서는 가장자리의 가닥도 제 길이를 지킨다. 짧으면 앞머리가 눈앞에서 끊긴다
        own = (1 + even * (r.uniform(.86, 1.04, many) - 1)) * (1 - .6 * even * rim * r.uniform(.4, 1, many)) * np.where(r.random(many) < d["thin"], r.uniform(.5, .88, many), 1)
        k = steps or (40 if self.lengthy else 26 if curl.max() > 0 or max(s.get("hang", 0) for s in d["strokes"]) > 5 else 12)
        u = np.linspace(0, 1, k) ** (1.4 if self.lengthy else 1)                           # 긴 올은 정수리의 둥근 데서 촘촘히 꺾는다
        p = sum(w[:, a, None, None] * along(way[j[:, a]], own[:, None] * u) for a in range(6)) + root[:, None] - nrm[:, None] * .03
        self.root, self.nrm, self.u, self.long = root, nrm, u[None, :, None], np.linalg.norm(np.diff(p, axis=1), axis=2).sum(1)[:, None, None]
        self.side, self.of, self.apart = unit(np.cross(nrm, p[:, 3] - p[:, 0])), main[j[:, 0]], apart[:, 0]
        knot = self.knots[self.of]
        p = self.gather(p, tight[j[:, 0]], r.random(many) < d["loose"])
        turn = (w * curl[j]).sum(1)
        if turn.max() > 0:
            p = self.curl(p, turn)
        p = self.stray(p)
        x = p[:, 1:].reshape(-1, 3)
        i, high = self.above(x)
        x += self.n[i] * (np.maximum(.05 + .05 * r.random(len(x)) + .09 * ramp(-self.inside[i], 0, .8) - high, 0) * (np.abs(high) < 3))[:, None]
        p[:, 1:] = x.reshape(many, k - 1, 3)
        return p, u, rim, knot

    def shapes(self) -> dict:
        d, r = self.d, self.r
        many, wet = int(self.total * d["density"]), d["wet"]
        p, u, rim, knot = self.lines(many)
        thick = d["thick"] * (1 + .08 * wet) * r.uniform(.7, 1.25, (many, 1)) * (1 - .35 * rim)[:, None]
        shade, name = r.choice(4, many, p=SHADES), "wet" if wet >= .5 else "lock"
        parts = [(knot == 0, p, thick * (1 - .45 * u ** 3))]
        out = {}
        for n, tie in enumerate(d["ties"], 1):
            if (who := knot == n).any():
                x, band = self.tied(np.where(who)[0], tie)
                parts.append((who, x, thick[who] * (1 - .45 * np.linspace(0, 1, x.shape[1]) ** 4)))
                out.setdefault(BAND, []).append(band)
        for who, x, radius in parts:
            if len(x) == many:
                x, radius = x[who], radius[who]
            for c in range(4):
                if (mine := shade[who] == c).any():
                    out.setdefault(f"{name}{c}", []).append(segments(x[mine], radius[mine]))
        return {k: np.concatenate(v) for k, v in out.items()}

    # ---------- 길잡이 → 부피가 있는 가닥
    def tresses(self) -> list[tuple]:
        """올과 같은 길로 나는 납작하고 뾰족한 가닥. [(재질, 꼭짓점, 네모, 방향, 결이 가는 쪽, 뿌리 0에서 끝 1)]. 가닥마다 넷 가운데 한 재질을 쓴다."""
        d = self.d
        self.r = r = np.random.default_rng(int(d["seed"]) + 1)
        p, u, rim, _ = self.lines(max(int(self.total * d["solid"]), 1), TRESS[0])
        m, k, (over, under) = len(p), p.shape[1], TRESS[1:]
        ahead = unit(np.gradient(p, axis=1))
        up = unit(p - self.middle)
        up = unit(up - ahead * (up * ahead).sum(2, keepdims=True))
        for _ in range(4):
            up[:, 1:-1] = unit(.5 * up[:, 1:-1] + .25 * (up[:, :-2] + up[:, 2:]))
        lean = (r.normal(0, .35, (m, 1, 1)))                                             # 저마다 조금 기울어 겹친 자리에 틈이 보인다
        side = np.cross(ahead, up)
        side, up = side * np.cos(lean) + up * np.sin(lean), up * np.cos(lean) - side * np.sin(lean)
        wide = d["broad"] * np.exp(np.clip(r.normal(0, .42, m), -.8, .55)) * (1 - .5 * rim) * np.clip(self.long[:, 0, 0] / 7, .35, 1.15)
        wide = wide[:, None] * ((.12 + .88 * ramp(u, 0, .3)) * np.clip(1 - ramp(u, .25 + .7 * d["blunt"], 1.) ** .9, 0, 1) + .003)       # 끝까지 도톰하다 급히 뾰족해지지 않게 길게 줄인다
        a = np.r_[np.linspace(0, np.pi, over, endpoint=False), np.linspace(np.pi, 2 * np.pi, under, endpoint=False)]
        x, y = np.cos(a), np.where(np.sin(a) > 0, np.sin(a), .4 * np.sin(a)) * d["full"]
        v = p[:, :, None] + wide[..., None, None] * (side[:, :, None] * x[:, None] + up[:, :, None] * y[:, None])
        n = unit(side[:, :, None] * (x * d["full"])[:, None] + up[:, :, None] * (np.sin(a) * (1 + 0 * x))[:, None])
        i = np.arange(k * len(a)).reshape(k, -1)
        i = np.c_[i, i[:, :1]]
        q = np.stack([i[:-1, :-1], i[:-1, 1:], i[1:, 1:], i[1:, :-1]], -1).reshape(-1, 4)
        shade, out = r.choice(4, m, p=SHADES), []
        for c in range(4):
            if len(mine := np.where(shade == c)[0]):
                f = (q[None] + (np.arange(len(mine)) * k * len(a))[:, None, None]).reshape(-1, 4)
                out.append((f"tress{c}", v[mine].reshape(-1, 3), f, n[mine].reshape(-1, 3), np.repeat(ahead[mine].reshape(-1, 3), len(a), 0), np.tile(np.repeat(u, len(a)), len(mine))))
        return out

    def tied(self, who, tie):
        """묶은 올: 뿌리에서 머리통을 따라 매듭으로 모이고, 매듭을 지나 꼬리가 된다. (올마다의 점, 끈의 토막)"""
        r, d, root, m, rolled = self.r, self.d, self.root[who], len(who), tie["roll"] > 0
        knot, out = self.place(np.array([tie["at"]], float))[0], toward(*np.array(tie["out"], float))
        side = unit(np.cross(out, [0, 0, 1]) + [1e-6, 0, 0])
        rise = np.cross(side, out)
        # 머리통을 따라 뿌리에서 매듭까지 가장 짧게 돈다
        a, b, t = unit(root - self.middle), unit(knot - self.middle), np.linspace(0, 1, 18)[None, :, None]
        turn = np.arccos(np.clip(a @ b, -1, 1))[:, None, None]
        way = unit((np.sin((1 - t) * turn) * a[:, None] + np.sin(t * turn) * b) / np.maximum(np.sin(turn), 1e-3))
        far = self.far[self.near[self.ways.near(way.reshape(-1, 3))[1]]].reshape(m, -1, 1)
        lift = np.array([max(x[2] for x in s["path"]) for s, _ in self.want])[self.of[who]][:, None, None]
        bed = .1 + .3 * r.random((m, 1, 1))
        x = self.middle + way * (far + bed * ramp(t, 0, .15) + lift * np.sin(np.pi * t) ** .7)
        # 매듭에서는 저마다 온 쪽으로 붙어 조인 자리를 채운다
        come = root - knot
        spot, size = np.arctan2(come @ rise, come @ side) + r.normal(0, .5, m), np.sqrt(r.random(m)) * tie["wide"]
        flat = np.stack([np.cos(spot), np.sin(spot)], 1) * size[:, None]
        x = x + ((knot + flat[:, :1] * side + flat[:, 1:] * rise)[:, None] - x[:, -1:]) * ramp(t, .45, 1)
        # 꼬리의 가운데 길: 나가던 쪽에서 아래로 꺾이거나, 매듭을 싸고돈다
        cm = np.linspace(0, tie["tail"], 400)
        if rolled:
            # 밑에서 한 바퀴 넓게 돌고, 그 위에 좁게 얹혀 가운데로 들어간다
            up = ramp(cm / tie["tail"], .4, 1)
            wide = tie["roll"] * ramp(cm, 0, 4) * (1 - .8 * up)
            angle = np.r_[0, np.cumsum(cm[1] / np.maximum(wide[1:], tie["roll"] * .4))]
            mid = out * (.4 + tie["full"] * (.5 * ramp(cm, 0, 4) + .75 * up))[:, None] + (side * np.cos(angle)[:, None] + rise * np.sin(angle)[:, None]) * wide[:, None]
        else:
            stiff = np.exp(-cm / tie["bend"])[:, None]
            go = unit(out * stiff + np.array([0, 0, -1.]) * (1 - stiff))
            mid = np.concatenate([[[0, 0, 0]], np.cumsum((go[1:] + go[:-1]) / 2, 0) * cm[1]])
        # 길이는 올마다, 또 다발마다 다르다. 가장 긴 올이 드물어야 끝이 자로 자른 듯하지 않다
        lead = r.choice(m, min(m, 40), replace=False)
        short = (.16 * r.beta(1.5, 3, len(lead)))[Points(np.c_[flat[lead], 0 * lead]).near(np.c_[flat, np.zeros(m)])[1]]
        own = 1 - (0 if rolled else 1) * np.minimum(.5 * r.beta(3, 5, m) + short + .35 * (r.random(m) < d["thin"]) * r.random(m), .7)
        at = own[:, None] * tie["tail"] * np.linspace(0, 1, 80 if rolled else 30) ** 1.15
        pick = lambda v: np.stack([np.interp(at, cm, v[:, k]) for k in range(3)], -1)
        centre, ahead = pick(mid), unit(pick(np.gradient(mid, axis=0)))
        up = unit(np.cross(np.broadcast_to(out if rolled else side, ahead.shape), ahead))
        across = np.cross(ahead, up)
        # 꼬리 안의 다발: 끝으로 갈수록 가까운 올끼리 모이고 저마다 조금씩 비낀다
        slip, more = np.zeros((m, at.shape[1], 2)), ramp(at / tie["tail"], .05, .9)[..., None]
        if rolled:                                                                       # 말아 올린 꼬리는 새끼줄처럼 꼬인다
            twist = .45 * at
            flat = flat[:, None]
            flat = np.stack([flat[..., 0] * np.cos(twist) - flat[..., 1] * np.sin(twist), flat[..., 0] * np.sin(twist) + flat[..., 1] * np.cos(twist)], -1)
        for size, pull in () if rolled else ((.36, .2), (.13, .45)):
            lead = r.choice(m, min(m, max(int((tie["wide"] / size) ** 2 * 3), 3)), replace=False)
            mine = Points(np.c_[flat[lead], 0 * lead]).near(np.c_[flat + r.normal(0, size * .15, flat.shape), np.zeros(m)])[1].ravel()
            slip += ((flat[lead][mine] - flat) * pull + r.normal(0, size * .6, (len(lead), 2))[mine])[:, None] * more
        full = 1 + (tie["full"] / tie["wide"] - 1) * ramp(at, 0, 7) * (1 - (.6 if rolled else .75) * ramp(at / tie["tail"], .8 if rolled else .35, 1))
        o = ((flat if rolled else flat[:, None]) + slip) * full[..., None]
        x = np.concatenate([x[:, :-1], knot + centre + o[..., :1] * across + o[..., 1:] * up], 1)
        for _ in range(2):
            x[:, 1:-1] = .5 * x[:, 1:-1] + .25 * (x[:, :-2] + x[:, 2:])
        u, beat, turn = np.linspace(0, 1, x.shape[1]), r.uniform(6, 16, (m, 1)), r.random((m, 1)) * 2 * np.pi
        x += (d["frizz"] * r.gamma(2., .5, m))[:, None, None] * 5 * u[:, None] * np.stack([np.sin(u * beat + turn), np.cos(u * beat * 1.3 + turn), 0 * u + 0 * turn], -1)
        y = x[:, 1:].reshape(-1, 3)
        i, high = self.above(y)
        x[:, 1:] = (y + self.n[i] * (np.maximum(np.repeat(.05 + bed[:, 0], x.shape[1] - 1) - high, 0) * (np.abs(high) < 3))[:, None]).reshape(m, -1, 3)
        a = np.linspace(0, 6 * np.pi, 90)[:, None]                                       # 끈은 매듭을 세 바퀴 감는다
        ring = knot + (side * np.cos(a) + rise * np.sin(a)) * (tie["wide"] + .1) + out * (a / (6 * np.pi) - .35) * .62
        return x, segments(ring[None], .15)

    def leaders(self, size, blur):
        """크기 size(cm)의 다발로 나눈다. (올마다의 다발 번호, 다발마다 앞장서는 올)"""
        lead = self.r.choice(len(self.root), min(max(int(self.total / size ** 2), 8), len(self.root)), replace=False)
        return Points(self.root[lead]).near(self.root + self.r.normal(0, blur * size, self.root.shape))[1], lead

    def gather(self, p, tight, loose):
        """작은 다발부터 큰 다발까지 끝으로 갈수록 모은다. 다발마다 세기와 비끼는 쪽이 다르고, 일부 올은 따르지 않는다."""
        r, u, wet = self.r, self.u, self.d["wet"]
        dry = np.array(self.d["bundles"], float).reshape(-1, 3)
        for size, pull, lean in dry[np.argsort(dry[:, 0])]:
            size, pull, lean = size * (1 - .25 * wet), pull + (.85 - pull) * .7 * wet, lean * (1 - .3 * wet)
            who, lead = self.leaders(size, .10)
            m, first = len(lead), lead[who]
            ratio = (self.long[first] / np.maximum(self.long, 1e-6))[:, 0, 0]
            same = ramp(np.minimum(ratio, 1 / np.maximum(ratio, 1e-6)), .2, .4)          # 짧은 올이 긴 올을 따르면 눈앞까지 끌려 내려온다
            on = np.clip(same * pull * (.45 + .9 * tight) * r.uniform(.5, 1.25, m)[who] * r.uniform(.6, 1.1, len(p)) * np.where(loose, .15, 1) * np.where(self.of[first] == self.of, 1, .15 * (1 - np.maximum(self.apart[first], self.apart)))
                         * (1 + .7 * wet), 0, .97) * np.clip(self.long[:, 0, 0] / 2.5, .15, 1)
            p = p + (p[first] + (self.root - self.root[first])[:, None] * (.3 - .2 * wet) - p) * on[:, None, None] * u ** (1.3 - .5 * wet)
            a, b = r.normal(0, lean, (2, m))
            p = p + (a[who, None] * self.side)[:, None] * self.long * u ** 1.6 + (np.abs(b[who, None]) * .22 * (1 - wet) * self.nrm)[:, None] * self.long * u ** 1.4
        return p

    def curl(self, p, turn):
        """감기는 머리: 한 다발이 같은 박자로 감긴다."""
        r, u, (size, pitch) = self.r, self.u, self.d["ring"]
        who, lead = self.leaders(size, .06)
        m, first, on = len(lead), lead[who], (turn > 0)[:, None, None]
        p = p + (p[first] + (self.root - self.root[first])[:, None] * .25 - p) * np.clip(.8 * r.uniform(.75, 1.1, len(p)), 0, .95)[:, None, None] * ramp(u, 0, .35) * on
        long = np.where(on, (self.long[first] + self.long) / 2, self.long)
        wide = turn * r.uniform(.7, 1.35, m)[who] * r.uniform(.8, 1.2, len(p))
        angle = 2 * np.pi * long * u / (pitch * r.uniform(.75, 1.3, m)[who] * r.uniform(.96, 1.04, len(p)))[:, None, None] + (r.random(m)[who] * 2 * np.pi + r.normal(0, .28, len(p)))[:, None, None]
        ahead = unit(np.gradient(p, axis=1))
        a = unit(np.cross(ahead, self.nrm[:, None] + 1e-3))
        return p + (wide[:, None, None] * ramp(long * u, .2, 2.2)) * (a * np.cos(angle) * np.where(r.random(m) < .5, 1, -1)[who][:, None, None] + np.cross(a, ahead) * (np.sin(angle) + .6))

    def stray(self, p):
        """올마다의 잔 흔들림과 튀는 올. 젖으면 잦아든다."""
        r, u, d, m, dry = self.r, self.u, self.d, len(p), 1 - .8 * self.d["wet"]
        beat, turn, size = r.uniform(2, 6, (2, m, 1, 1)), r.random((m, 1, 1)) * 2 * np.pi, (d["frizz"] * dry * r.gamma(2., .5, m))[:, None, None] * np.sqrt(self.long) * u
        p = p + size * (self.side[:, None] * np.sin(u * beat[0] + turn) + .8 * self.nrm[:, None] * np.sin(u * beat[1] + turn * 1.7))
        fly = (r.random(m) < d["fly"] * dry)[:, None, None]
        return p + fly * (r.normal(0, .14, (m, 1, 3)) + self.nrm[:, None] * .1) * np.minimum(self.long, 6) * u ** 1.5
