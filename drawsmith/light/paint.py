"""채색: 빛 엔진이 낸 값을 손으로 칠한 그림으로 옮긴다 (ARCHITECTURE.md D-35).

무엇을 그렸는지는 묻지 않는다. 화소마다의 색, 빛, 면의 방향, 거리와 「어느 부분인가」만 본다. 순서는 늘 같다.
명암을 몇 덩어리로 모으기 → 부분마다 그늘과 밝은 곳의 색 입히기 → 붓질 → 선 → 반짝임과 공기.

색과 굵기는 모두 화풍 파일의 `paint`가 정한다. 여기 적힌 기본값은 빛깔 없는 회색뿐이다. 굵기는 그 부분이 그림에서 차지하는 두께의 천분율이라, 그림 크기가 달라도 사과 한 알과 온몸에 같은 값을 쓴다.

    {"format": "drawsmith.style/1",
     "paint": {"parts": {"skin": {"cuts": [0.3, 0.6], "tones": [0.1, 0.5, 1], "shade": [[0, [80, 80, 80]], [1, [255, 255, 255]]], "brush": 6.5}, "*": {}},
               "line": {"width": 3}, "air": {"warm": 0.2}, "paper": [255, 255, 255]}}
"""
from __future__ import annotations

import ctypes as C
import fnmatch
import os
from pathlib import Path

import numpy as np

from .engine import LightError, build, gather, ptr
from .finish import broad
from .image import blur, middle, resize, wide
from .strands import LUMA, comb, smooth, thickness, trace

PART = {"cuts": [0.2, 0.42, 0.62, 0.82], "tones": [0.08, 0.3, 0.52, 0.76, 0.96], "soft": 0.03, "keep": 0.4, "by": "light", "thin": 0, "comb": 0, "strand": 0, "mass": 0, "pen": None, "edge": None, "range": [3, 88], "even": 0, "iron": 0, "bright": 1.15,
        "shade": [[0, [80, 80, 80]], [0.5, [175, 175, 175]], [1, [255, 255, 255]]],
        "vivid": 1.05, "brush": 6.5, "gloss": 0, "gloss_from": 1.15, "gloss_soft": 0, "gloss_rough": 0, "pattern": 0, "line": 1, "fold": 0, "valley": 0, "rim": 0}
"""부분 하나를 칠하는 법의 기본값.
cuts = 명암을 끊는 자리(0 = 가장 어두운 곳, 1 = 밝은 곳), tones = 끊긴 단마다의 밝기(cuts보다 하나 많음), soft = 단 사이의 무름, keep = 본래의 부드러운 굴곡을 남기는 몫,
by = 명암을 읽는 곳(light = 받은 빛, color = 바탕색까지 든 밝기. 털처럼 올 하나하나가 명암인 것에 쓴다), thin = 올 사이로 밑이 비치는 성긴 것(1). 밑의 부분에서 올의 색을 걷어 내고, 올 하나하나를 뭉개지 않고 얹는다, comb = 올의 밝기를 결 따라 고르는 길이(부분 두께의 천분율. by가 color일 때), strand = 고른 뒤에도 남길 낱올의 몫(0~1), mass = 튀는 올을 걷고 다발을 덩어리로 뭉치는 폭(부분 두께의 천분율. 0이면 올 그대로), pen = 그 위에 가는 붓으로 획을 긋는 법(PEN. 없으면 긋지 않는다), edge = 둘레를 가는 붓으로 긋는 법(EDGE. 없으면 line대로 긋는다),
range = 가장 어두운 곳과 밝은 곳으로 볼 자리(그 부분의 화소를 밝기로 줄 세운 백분율), iron = 바탕색의 잔물결을 고르는 폭(부분 두께의 천분율. 짜임이 화소와 어긋나 생긴 동심원 같은 것을 지운다), even = 바탕색의 잔무늬를 지우는 몫(0~1. 땀구멍처럼 그림에서는 얼룩이 되는 것), bright = 바탕색을 밝히는 배수(사진기의 노출처럼, 재질의 본디 색은 눈에 보이는 것보다 어둡다),
shade = 밝기마다 바탕색에 곱하는 색(0~255), vivid = 색의 짙기, brush = 붓의 크기(부분 두께의 천분율), gloss·gloss_from = 반짝임의 세기와 시작하는 밝기, gloss_soft = 반짝임이 퍼지는 폭(부분 두께의 천분율. 0이면 거울처럼 또렷함),
gloss_rough = 겉의 잔 굴곡이 반짝임을 깨는 정도(0~1), pattern = 점과 줄무늬처럼 붓질에 뭉개진 바탕무늬를 되살리는 몫(0~1),
line = 겉과 경계의 선, fold = 접힌 자리의 선, valley = 어두운 골의 선, rim = 가장자리에 걸리는 뒷빛."""
PEN = {"wide": 2.5, "long": 300, "full": 1, "vary": 0.2, "over": 0.15, "dark": 0.15, "light": 0.1, "strength": 0.8, "wash": 0.35, "ink": 0, "calm": 8, "tip": 0}
"""가는 붓. 올마다가 아니라 결을 따라 손으로 그은 획이다. 양 끝이 가늘고, 덩어리의 끝을 조금 넘어가 가장자리를 톱니 대신 붓끝으로 맺는다.
wide = 획의 굵기(line의 width와 같은 단위), long = 획의 길이(그 부분 두께의 천분율. thin인 부분은 털 한 올이라 wide와 같은 단위), full = 획이 덮는 겹, vary = 획마다 밝기가 다른 정도, over = 끝을 넘어가는 몫(획 길이의 비),
dark·light = 짙은 획과 밝은 획의 몫(0~1), strength = 물감의 짙기, wash = thin인 부분에서 획을 긋기 전에 엷게 깔아 두는 물감의 짙기,
ink = 획의 색에서 그 부분의 가장 짙은 그늘색이 차지하는 몫(0이면 바닥의 색을 따라가고, 1이면 밝은 곳에서도 짙은 먹 한 가지), calm = 획의 방향과 둘레를 고르는 폭(wide와 같은 단위). 클수록 옆 가닥과 나란하고 윤곽이 매끈하다,
tip = 아래로 늘어진 끝에서 갈래를 뾰족하게 빼는 길이(그 덩어리 두께의 천분율. 0이면 뭉툭하게 둔다)."""
EDGE = {"wide": 8, "under": 0.3, "long": 12, "strength": 0.9, "ink": None, "calm": 6, "over": 0.1, "out": 0, "fringe": 1}
"""부분의 둘레를 세필로 긋는 법. 경계마다 고르게 서는 line 대신, 둘레를 따라가며 겹쳐 그은 획이라 굵기가 자리마다 달라진다. 값이 같은 부분들은 한 덩어리로 보고 그 바깥 둘레만 긋는다.
wide = 위쪽 둘레의 굵기(그 덩어리 두께의 천분율이라 멀리서 본 그림에서도 같은 비례로 가늘어진다), under = 아래쪽 둘레가 그것의 몇 배인지(1이면 고름), long = 획의 길이(wide의 배수), strength = 물감의 짙기, ink = 색(0~255. 없으면 그 부분의 가장 짙은 그늘색), calm = 둘레를 고르는 폭(wide와 같은 단위),
over = 뾰족한 모서리에서 획이 넘어가는 몫, out = 1이면 빈 종이와 맞닿은 둘레만 긋는다, fringe = 이 부분에 바싹 난 성긴 올을 남기는 몫(0~1)."""
LINE = {"width": 2.8, "strength": 0.86, "ink": [75, 75, 75], "press": 0.4}
"""선. width = 굵기(그림 속 덩어리 두께의 천분율), ink = 그 자리 색에 곱하는 색, press = 손의 힘이 달라지는 폭."""
AIR = {"warm": 0, "warm_color": [255, 255, 255], "warm_at": [0.95, -0.02], "vignette": 0, "vivid": 1.0, "rim_from": [-0.9, 0.5], "rim_color": [255, 255, 255]}
"""공기. warm = 한쪽에서 번지는 따뜻한 빛과 그 자리, vignette = 네 귀퉁이를 누르는 정도, rim_from = 뒷빛이 오는 쪽(오른쪽, 위)."""
WALL = {"colors": [[0, [150, 150, 150]], [1, [235, 235, 235]]], "lit_at": [0.3, 0.12], "mottle": 0.07}
"""뒷벽(back). colors = 밝기마다의 색, lit_at = 빛이 번지는 자리, mottle = 얼룩의 세기. 적지 않으면 paper 한 가지 색."""
KEYS = {"parts", "line", "air", "paper", "back", "contrast", "without"}
"""without = 이 화풍에서 그리지 않을 털의 재질(솜털처럼 그림에서는 점이 되는 것). 장면에서 바로 칠할 때만 듣는다."""
MIDDLE = 0.55                                 # 대비를 올릴 때 그대로 두는 밝기. 이보다 어두우면 더 어둡게, 밝으면 더 밝게
DIM = 0.5                                     # 한 부분이 통째로 그늘에 들었으면 온 그림의 밝은 곳에 견주어 이보다 어둡게 남긴다

_LIB: C.CDLL | None = None


def brushes() -> C.CDLL:
    global _LIB
    if _LIB is None:
        _LIB = C.CDLL(str(build(Path(__file__).with_name("paint.cpp"))))
    return _LIB


def recipe(style: dict) -> dict:
    """화풍 파일의 paint를 살피고 빠진 값을 채운다."""
    p = style.get("paint")
    if not isinstance(p, dict):
        raise LightError("화풍 파일에 채색(paint)이 없습니다.", "paint")

    def fill(base: dict, given, where: str) -> dict:
        if not isinstance(given, dict):
            raise LightError("객체여야 합니다.", where)
        if lost := sorted(set(given) - set(base)):
            raise LightError(f"모르는 항목: {', '.join(lost)}", where)
        return {**base, **given}

    if lost := sorted(set(p) - KEYS):
        raise LightError(f"모르는 항목: {', '.join(lost)}", "paint")
    rest = fill(PART, p.get("parts", {}).get("*", {}), "paint.parts.*")
    parts = {k: fill(rest, v, f"paint.parts.{k}") for k, v in p.get("parts", {}).items() if k != "*"}
    for k, v in {**parts, "*": rest}.items():
        if len(v["tones"]) != len(v["cuts"]) + 1:
            raise LightError("tones는 cuts보다 하나 많아야 합니다.", f"paint.parts.{k}")
        if v["by"] not in ("light", "color"):
            raise LightError("by는 light나 color여야 합니다.", f"paint.parts.{k}.by")
        if v["pen"]:
            v["pen"] = fill(PEN, v["pen"], f"paint.parts.{k}.pen")
        if v["edge"]:
            v["edge"] = fill(EDGE, v["edge"], f"paint.parts.{k}.edge")
    return {"parts": parts, "*": rest, "line": fill(LINE, p.get("line", {}), "paint.line"), "air": fill(AIR, p.get("air", {}), "paint.air"),
            "paper": p.get("paper", [255, 255, 255]), "contrast": p.get("contrast", 1), "without": p.get("without", []),
            "back": fill(WALL, p["back"], "paint.back") if "back" in p else None}


def way_of(p: dict, name: str) -> dict:
    """이 이름의 부분을 칠하는 법. 이름이 꼭 맞는 것, 별표로 맞는 것, 나머지의 차례로 찾는다."""
    return p["parts"].get(name) or next((v for k, v in p["parts"].items() if fnmatch.fnmatchcase(name, k)), p["*"])


def steps(v: np.ndarray, cuts, tones, soft: float) -> np.ndarray:
    out = np.full(v.shape, tones[0], "f4")
    for e, a, b in zip(cuts, tones[:-1], tones[1:]):
        out += (b - a) * smooth(e - soft, e + soft, v)
    return out


def ramp(v: np.ndarray, table) -> np.ndarray:
    at = [t[0] for t in table]
    return np.stack([np.interp(v, at, [t[1][c] / 255 for t in table]) for c in range(3)], -1).astype("f4")


def harden(v: np.ndarray, k: float) -> np.ndarray:
    """빛의 대비를 k배로 올린다. 가장 어두운 곳과 가장 밝은 곳은 그대로라 색이 날아가거나 묻히지 않는다."""
    v = np.clip(v, 0, 1)
    return np.where(v < MIDDLE, MIDDLE * (v / MIDDLE) ** k, 1 - (1 - MIDDLE) * ((1 - v) / (1 - MIDDLE)) ** k).astype("f4")


def around(img: np.ndarray, how) -> np.ndarray:
    """둘레 아홉 칸에서 how(np.maximum이나 np.minimum)로 고른 값."""
    for axis in (0, 1):
        p = np.pad(img, [(1, 1) if a == axis else (0, 0) for a in range(img.ndim)], mode="edge")
        cut = lambda i: p[(slice(None),) * axis + (slice(i, i + img.shape[axis]),)]
        img = how(how(cut(0), cut(1)), cut(2))
    return img


def unspot(img: np.ndarray, reach: int) -> np.ndarray:
    """어느 쪽으로 재어도 reach(화소)보다 짧은 어두운 점을 둘레의 밝기로 메운다. 그보다 긴 선은 그 선이 뻗은 쪽에서 살아남는다."""
    pad = [(reach, reach)] * 2 + [(0, 0)] * (img.ndim - 2)
    wide_, kept = np.pad(img, pad, mode="edge"), []
    for d in ((0, 1), (1, 0), (1, 1), (1, -1)):
        high = np.max([np.roll(wide_, (d[0] * k, d[1] * k), (0, 1)) for k in range(reach)], 0)
        kept.append(np.min([np.roll(high, (-d[0] * k, -d[1] * k), (0, 1)) for k in range(reach)], 0))
    return np.min(kept, 0)[reach:-reach, reach:-reach]


def sealed(color: np.ndarray, cells: np.ndarray, shares: np.ndarray, ways: list) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """면과 면의 이음매로 새어 든 빛줄기 한둘을 메운다. 한 칸이나 두 칸 밖의 둘레에 같은 것이 없는 옅은 몫은 거기 있는 것이 아니라 뒤의 것이 비친 것이다."""
    def lone(a):                                                         # 옅고, 둘레에는 없다
        ring = lambda k: np.max([np.roll(a, (j, i), (0, 1)) for j in range(-k, k + 1) for i in range(-k, k + 1) if max(abs(j), abs(i)) == k], 0)
        return (a > 0) & (a < 0.35) & (np.minimum(ring(1), ring(2)) < 0.01)

    shares, color, cells = shares.copy(), color.copy(), cells.copy()
    whole, seam = shares.sum(-1), np.zeros(cells.shape[:2], bool)
    for i, v in enumerate(ways):
        if not (v["thin"] or v["mass"]):
            here = lone(shares[..., i])
            shares[..., i][here] = 0
            seam |= here
    seam |= lone(1 - cells[..., 3])
    if seam.any():
        full = np.where(cells[..., 3] > 0.6, 1, cells[..., 3])
        scale = (full / np.maximum(cells[..., 3], 1e-3))[seam][:, None]
        shares[seam] *= (np.maximum(whole, full)[seam] / np.maximum(shares.sum(-1)[seam], 1e-3))[:, None]
        color[seam] *= scale
        cells[..., 3:7][seam] *= scale
        for k in (7, 8, 9, 11):
            cells[..., k][seam] = middle(cells[..., k])[seam]
    return color, cells, shares


def gathered(color: np.ndarray, cells: np.ndarray, shares: np.ndarray, ways: list, way: np.ndarray | None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """mass를 적은 부분의 올을 덩어리로 뭉친다. 반 넘게 덮인 곳은 채우고, 튀어나온 낱올은 걷어 밑의 것이나 빈 종이를 드러낸다."""
    pick = [i for i, v in enumerate(ways) if v["mass"]]
    if not pick or shares[..., pick].max() < 0.5:
        return color, cells, shares
    kin = shares[..., pick].sum(-1)
    size = thickness(kin)
    r = max(size * max(ways[i]["mass"] for i in pick) / 1000, 0.8)
    loose = max([1, *(1 + ways[i]["pen"]["calm"] / 5 for i in pick if ways[i]["pen"])])              # 획을 그을 것이면 둘레를 매끈하게 두고 끝은 획이 맺는다
    new = smooth(0.4, 0.6, blur(blur(kin, r * loose), 0.7))[..., None]
    x, k = np.concatenate([color, cells, shares], -1).astype("f4"), 3 + cells.shape[-1]
    far = (2, 6, 18, 54)
    solid, whole = x[..., :k].copy(), np.maximum(x[..., 6:7], 0.05)      # 덩어리 안은 빈틈없이 덮은 것으로 본다
    for a, b in ((0, 3), (7, 10), (15, 16)):                             # 색, 바탕색, 공기는 덮은 몫이 곱해져 있다
        solid[..., a:b] /= whole
    solid[..., 6] = 1
    full = np.concatenate([solid, shares[..., pick] / np.maximum(kin, 1e-3)[..., None]], -1)
    full = spread(full, smooth(0.5, 0.7, kin).astype("f4"), far)
    if way is not None:                                                  # 색이 다른 올도 결 따라 갈래로 모은다
        for j in range(len(pick)):
            full[..., k + j] = comb(full[..., k + j], kin, blur(way[..., :2], 1.0), max(size / 8, 2))
    part = full[..., k:] / np.maximum(full[..., k:].sum(-1, keepdims=True), 1e-3)
    x[..., [k + i for i in pick]] = 0
    rest = spread(x, (kin < 0.04).astype("f4"), far)
    out = rest * (1 - new)
    out[..., :k] += full[..., :k] * new
    out[..., [k + i for i in pick]] += part * new
    return out[..., :3], out[..., 3:k], out[..., k:]


def spread(img: np.ndarray, on: np.ndarray, sizes) -> np.ndarray:
    """on이 0인 자리를 가까운 칠의 색으로 메운다. 가장자리에서 바깥 색이 붓에 묻지 않게."""
    out, have = img.copy(), (on > 0.6).astype("f4")
    for s in sizes:
        w = wide(have[..., None], s)
        near = wide(out * have[..., None], s) / np.maximum(w, 0.02)
        out = np.where((have[..., None] > 0) | (w < 0.02), out, near)
        have = np.maximum(have, (w[..., 0] >= 0.02).astype("f4"))
    return out


def grain(h: int, w: int, size: float, seed: int) -> np.ndarray:
    """size(화소)마다 고르게 바뀌는 무작위 값(평균 0, 폭 약 1)."""
    v = np.random.default_rng(seed).normal(0, 1, (int(h / size) + 3, int(w / size) + 3))
    return resize(v, int(np.ceil((v.shape[1]) * size)), int(np.ceil(v.shape[0] * size)))[:h, :w]


def glare(shine: np.ndarray, on: np.ndarray, v: dict) -> np.ndarray:
    """따로 받은 튄 빛을, 가장 센 곳의 절반이 반짝임이 시작하는 밝기가 되게 맞춘다."""
    bright = shine @ LUMA
    return bright / max(float(np.percentile(bright[on], 99.3)) if on.any() else 1.0, 1e-6) * v["gloss_from"] * 2


def sheen(level: np.ndarray, v: dict, size: float, on: np.ndarray) -> np.ndarray:
    """반짝임(0~1). 매끈한 겉은 또렷하게 비치고, 잔 굴곡이 있는 겉은 퍼지고 군데군데 끊긴다."""
    if not v["gloss"]:
        return np.zeros_like(level)
    a = v["gloss_from"]
    shine = smooth(a, a * 1.35, blur(level, 1.0)) * on
    if v["gloss_soft"]:
        k = size * v["gloss_soft"] / 1000
        shine = wide(shine[..., None].astype("f4"), k)[..., 0] * 0.7 + wide(shine[..., None].astype("f4"), 2.5 * k)[..., 0] * 0.5
    if v["gloss_rough"]:
        rough = grain(*level.shape, max(size / 220, 1.2), 5) * 0.5 + grain(*level.shape, max(size / 25, 3), 6) * 0.4
        shine = shine * np.clip(1 + v["gloss_rough"] * rough, 0.3, 1.5)
    return np.clip(shine, 0, 1)


def wall(p: dict, h: int, w: int) -> np.ndarray:
    """뒷벽. 한쪽에서 번지는 빛과 얼룩을 큰 붓으로 칠한다."""
    y, x = np.mgrid[0:h, 0:w].astype("f4") / np.float32([h, w])[:, None, None]
    side = max(h, w)
    v = 0.4 + 0.34 * np.exp(-((x - p["lit_at"][0]) / 0.42) ** 2 - ((y - p["lit_at"][1]) / 0.42) ** 2) - 0.22 * x
    v = v + p["mottle"] * (grain(h, w, side / 7.5, 1) * 0.6 + grain(h, w, side / 20, 2) * 0.4)
    return brush(ramp(np.clip(v, 0, 1), p["colors"]), np.full((h, w), side * 0.012), side / 700)


def brush(img: np.ndarray, size: np.ndarray, fine: float) -> np.ndarray:
    """결을 따라 붓질한다. size = 화소마다 붓의 반지름, fine = 결을 읽는 폭(화소)."""
    gy, gx = np.gradient(blur(img.mean(2), fine))
    e, f, g = (wide(v[..., None], 4 * fine)[..., 0] for v in (gx * gx, gx * gy, gy * gy))
    lean = np.sqrt((e - g) ** 2 + 4 * f * f) / (e + g + 1e-7) * 0.9
    img, way, lean, size = (np.ascontiguousarray(v, "f4") for v in (img, 0.5 * np.arctan2(2 * f, e - g) + np.pi / 2, lean, size))
    out = np.empty_like(img)
    brushes().brush(img.shape[1], img.shape[0], ptr(img), ptr(way), ptr(lean), ptr(size), ptr(out), os.cpu_count())
    return out


def pen(img: np.ndarray, cover: np.ndarray, way: np.ndarray, look: np.ndarray, p: dict, thick: float, seed: int, sparse: bool = False) -> np.ndarray:
    """cover가 덮은 자리에 결을 따라 가는 획을 긋는다. look = 획이 묻힐 물감(화소마다 색). 짙은 획부터 긋고 밝은 획을 위에 얹는다. sparse = 올이 드문드문 난 것. 한 획이 곧 털 한 올이다."""
    r, half, long = np.random.default_rng(seed), max(thick * p["wide"] / 2000, 0.3), max((thick if sparse else thickness(cover)) * p["long"] / 1000, 3)
    chance = np.where(cover > (0.03 if sparse else 0.5), cover, 0).ravel().astype("f8")
    n = int(p["full"] * chance.sum() / (2 * max(half, 0.5) * long * 0.6))
    if n < 1:
        return img
    k = r.choice(chance.size, n, p=chance / chance.sum())
    at = np.stack([k % cover.shape[1], k // cover.shape[1]], 1) + r.uniform(-0.5, 0.5, (n, 2))
    rim = None
    if not sparse:
        soft = blur(cover, max(thick * p["calm"] / 2000, 2.0))
        rim = -np.stack(np.gradient(soft)[::-1], -1)
        rim /= np.maximum(np.linalg.norm(rim, axis=-1, keepdims=True), 1e-6)
    path, press = trace(at, blur(way[..., :2].astype("f4"), max(thick / 60 if sparse else thick * p["calm"] / 1000, 1.5)), blur(cover, 1.0), long * r.uniform(0.5, 1.2, n), p["over"], r, 0.04 if sparse else 0.3, rim=rim)
    ink = look[k // cover.shape[1], k % cover.shape[1]]
    kind = r.random(n)
    tone = np.exp(r.normal(0, p["vary"], n)) * np.where(kind < p["dark"], 0.55, np.where(kind > 1 - p["light"], 1.4, 1))
    ink = np.concatenate([np.clip(ink * tone[:, None], 0, 1), np.full((n, 1), p["strength"])], 1)
    order = np.argsort(ink[:, :3].mean(1) + r.normal(0, 0.12, n), kind="stable")
    img, path, wide_, ink = (np.ascontiguousarray(v, "f4") for v in (img.copy(), path[order], (press * half * r.uniform(0.7, 1.3, (n, 1)))[order], ink[order]))
    brushes().pen(img.shape[1], img.shape[0], ptr(img), n, path.shape[1], ptr(path), ptr(wide_), ptr(ink))
    return img


def drawn_out(a: np.ndarray, reach: int) -> np.ndarray:
    """길게 이어진 것만 남긴다. 땀구멍과 올의 요철이 남긴 점은 어느 쪽으로도 이어지지 않으므로 선이 아니다."""
    best = np.zeros_like(a)
    for t in np.arange(8) * np.pi / 8:
        at = [(round(k * np.sin(t)), round(k * np.cos(t))) for k in range(-reach, reach + 1)]
        best = np.maximum(best, sum(np.roll(a, s, (0, 1)) for s in at) / len(at))
    return a * smooth(0.35, 0.6, best / np.maximum(around(a, np.maximum), 0.05))


def tufts(img: np.ndarray, cover: np.ndarray, way: np.ndarray, base: np.ndarray, look: np.ndarray, p: dict, thick: float, seed: int) -> np.ndarray:
    """덩어리의 끝을 갈래마다 붓끝처럼 뺀다. 결이 둘레를 뚫고 아래로 나가는 자리에서만 긋고, 옆으로 스치는 둘레는 그대로 둔다. base = 덩어리의 색, look = 가는 획의 색."""
    r, long, count = np.random.default_rng(seed), thickness(cover) * p["tip"] / 1000, 10
    if long < 3:
        return img
    s = blur(cover.astype("f4"), max(thick * p["calm"] / 2000, 2.0))
    gy, gx = np.gradient(s)
    steep = np.maximum(np.hypot(gx, gy), 1e-6)
    flow = blur(way[..., :2].astype("f4"), max(long / 12, 1.5))
    turn = 0.5 * np.arctan2(flow[..., 1], flow[..., 0])
    dx, dy = np.cos(turn), np.sin(turn)
    down = np.where(dy < 0, -1, 1)
    dx, dy = dx * down, dy * down
    late = 1                                                             # 뿌리가 난 쪽의 둘레는 끝이 아니다
    if way.shape[-1] > 3:
        near = [wide(way[..., c:c + 1].astype("f4"), max(long / 8, 2))[..., 0] for c in (3, 2)]
        late = near[0] / np.maximum(near[1], 1e-3)
    out = -(dx * gx + dy * gy) / steep                                   # 1이면 곧게 뚫고 나간다
    ys, xs = np.nonzero((np.abs(s - 0.5) < steep * 0.7) & (steep > 0.004) & (out > 0.45) & (dy > 0.5) & (late > 0.62))
    n = int(len(xs) / max(long * 0.035, 1))
    if n < 1:
        return img
    k = r.integers(0, len(xs), n)
    j, i = ys[k], xs[k]
    d, size = np.stack([dx[j, i], dy[j, i]], 1), long * r.uniform(0.35, 1, n) * smooth(0.4, 0.85, out[j, i])
    bend = r.normal(0, 0.06, n)[:, None] * np.stack([-d[:, 1], d[:, 0]], 1)
    t = np.linspace(0, 1, count)[None, :, None]
    start = np.stack([i, j], 1) - d * (size * 0.8)[:, None]
    path = start[:, None] + (d[:, None] * t + bend[:, None] * t * t) * (size * 1.8)[:, None, None]
    half = (long * 0.05 * r.uniform(0.6, 1.2, n))[:, None] * (1 - t[..., 0]) ** 0.8 * smooth(0, 0.35, t[..., 0])
    a, b = np.clip((start[:, 1]).astype(int), 0, s.shape[0] - 1), np.clip(start[:, 0].astype(int), 0, s.shape[1] - 1)
    body = np.concatenate([np.clip(base[a, b] * np.exp(r.normal(0, 0.06, n))[:, None], 0, 1), np.full((n, 1), 1.0)], 1)
    line = np.concatenate([look[a, b], np.full((n, 1), p["strength"])], 1)
    thin = np.minimum(half, max(thick * p["wide"] / 2000, 0.4) * 0.8)
    side = np.stack([-d[:, 1], d[:, 0]], 1)[:, None] * (half * r.uniform(-0.8, 0.8, (n, 1)))[..., None]
    paths, widths, inks = np.stack([path, path + side], 1), np.stack([half, thin], 1), np.stack([body, line], 1)         # 갈래 하나마다 그 위에 가는 올 하나
    paths, widths, inks = (np.ascontiguousarray(v.reshape(2 * n, *v.shape[2:]), "f4") for v in (paths, widths, inks))
    img = np.ascontiguousarray(img, "f4").copy()
    brushes().pen(img.shape[1], img.shape[0], ptr(img), 2 * n, count, ptr(paths), ptr(widths), ptr(inks))
    return img


def border(img: np.ndarray, share: np.ndarray, cover: np.ndarray, tone: np.ndarray, p: dict, thick: float, seed: int, way: np.ndarray | None = None) -> np.ndarray:
    """share(부분이 차지한 몫)의 둘레를 따라 가는 붓으로 긋는다. way = 올이 누운 쪽. 주면 올의 끝이 맺힌 둘레는 건너뛰고 올과 나란한 둘레만 긋는다."""
    r, half, count = np.random.default_rng(seed), max(thick * p["wide"] / 2000, 0.4), 9
    soft = max(thick * p["calm"] / 1000, 1.0)
    s = blur(smooth(0.35, 0.65, blur(share.astype("f4"), 1.2 * soft)).astype("f4"), soft)                  # 떨어져 나온 작은 조각은 둘레가 아니다
    gy, gx = np.gradient(s)
    steep = np.hypot(gx, gy)
    edge = (np.abs(s - 0.5) < steep) & (steep > 0.004)
    if p["out"]:
        edge &= wide(cover[..., None].astype("f4"), max(half * 3, 3))[..., 0] < 0.85
    ys, xs = np.nonzero(edge)
    long = half * 2 * p["long"]
    n = int(len(xs) * 5 / long) if len(xs) else 0                       # 자리마다 두세 획이 겹친다
    if n < 1:
        return img
    k = r.integers(0, len(xs), n)

    def read(q):
        j, i = np.clip(np.rint(q[:, 1]).astype(int), 0, s.shape[0] - 1), np.clip(np.rint(q[:, 0]).astype(int), 0, s.shape[1] - 1)
        g = np.stack([gx[j, i], gy[j, i]], 1)
        return s[j, i] + ((q - np.stack([i, j], 1)) * g).sum(1), g, np.linalg.norm(g, axis=1)

    def near(q):                                                         # 둘레의 한가운데로 당긴다
        for _ in range(2):
            v, g, m = read(q)
            q = q - g * np.clip((v - 0.5) / np.maximum(m, 0.004) ** 2, -2 / np.maximum(m, 0.004), 2 / np.maximum(m, 0.004))[:, None]
        return q

    start, step = near(np.stack([xs[k], ys[k]], 1).astype("f8")), long * r.uniform(0.6, 1.2, n) / (2 * count)
    halves = []
    for side in (1, -1):
        q, d, out, spare = start, None, [], step * 2 * count * p["over"]
        for _ in range(count):
            _, g, m = read(q)
            t = np.stack([-g[:, 1], g[:, 0]], 1) / np.maximum(m, 1e-6)[:, None] * side
            sharp = np.zeros(n, bool) if d is None else ((t * d).sum(1) < 0.75) | (spare < step * 2 * count * p["over"])
            go = np.where(sharp, np.minimum(step, np.maximum(spare, 0)), step)
            spare = np.where(sharp, spare - go, spare)
            d = t if d is None else np.where(sharp[:, None], d, t)
            q = np.where(sharp[:, None], q + d * go[:, None], near(q + d * go[:, None]))
            out.append(q)
        halves.append(out)
    path = np.stack(halves[1][::-1] + [start] + halves[0], 1)
    _, g, m = read(path.reshape(-1, 2))
    top = smooth(-0.35, 0.5, g[:, 1] / np.maximum(m, 1e-6)).reshape(n, -1)                                # 위쪽 둘레는 안쪽이 아래에 있다
    press = np.sqrt(1 - np.linspace(-1, 1, 2 * count + 1) ** 2) * (p["under"] + (1 - p["under"]) * top)
    if way is not None:
        flow, q = blur(way[..., :2].astype("f4"), max(thick * p["calm"] / 1000, 1.5)), path.reshape(-1, 2)
        j, i = np.clip(np.rint(q[:, 1]).astype(int), 0, s.shape[0] - 1), np.clip(np.rint(q[:, 0]).astype(int), 0, s.shape[1] - 1)
        c, d = g[:, 1] / np.maximum(m, 1e-6), -g[:, 0] / np.maximum(m, 1e-6)                                # 둘레가 뻗은 쪽
        along = (flow[j, i] * np.stack([c * c - d * d, 2 * c * d], 1)).sum(1) / np.maximum(np.linalg.norm(flow[j, i], axis=1), 1e-3)
        press = press * smooth(-0.3, 0.5, along).reshape(n, -1)
    ink = np.tile(np.append(tone, p["strength"]), (n, 1))
    img, path, press, ink = (np.ascontiguousarray(v, "f4") for v in (img.copy(), path, press * half * r.uniform(0.85, 1.1, (n, 1)), ink))
    brushes().pen(img.shape[1], img.shape[0], ptr(img), n, path.shape[1], ptr(path), ptr(press), ptr(ink))
    return img


def lines(q: dict, cells: np.ndarray, shares: np.ndarray, ways: list, level: np.ndarray, n: np.ndarray, thick: float, veil: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """(안쪽의 선, 바깥 윤곽). veil = 획으로 따로 긋는 올이 덮은 몫. 올은 살에서 떠 있지만 앞뒤로 겹친 경계가 아니다. 부분이 바뀌는 곳, 앞뒤로 겹친 곳, 접힌 곳, 어두운 골에 긋는다."""
    h, w = level.shape
    size = max(thick * q["width"] / 1000 / 2, 0.55)
    much = lambda k: sum(shares[..., i] * v[k] for i, v in enumerate(ways)).astype("f4")
    on = cells[..., 3]
    solid = around((on > 0.5).astype("f4"), np.minimum) > 0
    far = np.where(on > 0.5, np.log(np.maximum(cells[..., 11], 1e-3)), 0).astype("f4")
    step = np.zeros((h, w), "f4")
    for axis in (0, 1):                                                  # 비스듬한 면의 고른 기울기는 양옆의 기울기를 빼서 지운다
        a, b, c, d = (np.roll(far, -k, axis) for k in (-3, -1, 1, 3))
        whole = np.logical_and.reduce([np.roll(on > 0.5, -k, axis) for k in range(-3, 4)])
        step = np.maximum(step, whole * (np.abs(c - b) - 1.5 * np.maximum(np.abs(b - a), np.abs(d - c))))
    step = drawn_out(smooth(0.0012, 0.004, step).astype("f4"), max(int(thick / 100), 6))
    if veil is not None:
        step = step * (1 - np.clip(blur(around((veil > 0.02).astype("f4"), np.maximum), 1.5) * 2, 0, 1))
    part = np.max([(around(s, np.maximum) - around(s, np.minimum)) * min(v["line"], 1) * min(thickness(s) / (12 * size), 1) for s, v in zip(np.moveaxis(shares, -1, 0), ways)], 0)     # 작은 부분을 굵은 선이 덮지 않게
    turn = sum(1 - (n * np.roll(n, 2, a)).sum(-1) for a in (0, 1))
    fold = smooth(0.05, 0.3, turn) * solid * much("fold")
    fine = max(thick / 600, 0.7)
    dent = blur(level, 3 * fine) - blur(level, fine)
    valley = smooth(0.012, 0.075, dent) * solid * much("valley")
    fold, valley = (drawn_out(a.astype("f4"), max(int(6 * fine), 6)) for a in (fold, valley))
    grid = np.random.default_rng(4).random((max(int(h / thick * 7), 1) + 3, max(int(w / thick * 7), 1) + 3))
    press = 1 + q["press"] * (resize(grid, w, h) - 0.5) * 2              # 손의 힘
    inner = np.maximum(step * much("line"), part * solid)
    full = 1.5 + size
    inner = 1 - (1 - np.clip(blur(inner, size) * full * press, 0, 1)) * (1 - np.clip(blur(np.maximum(fold, valley), size * 0.7) * press, 0, 1))
    body = max((min(v["line"], 1) for i, v in enumerate(ways) if not v["edge"] and shares[..., i].max() > 0.5), default=0)
    outer = sum(shares[..., i] * (max(v["line"], body) if v["edge"] and not v["edge"]["out"] else v["line"]) for i, v in enumerate(ways)).astype("f4")     # 세필로 두른 부분이 다른 부분에 붙어 있으면 빈 종이와 맞닿은 곳에서도 그 윤곽이 이어진다
    rim = (around(on, np.maximum) - around(on, np.minimum)) * np.maximum(blur(outer, 2), around(outer, np.maximum))
    return inner, np.clip(blur(np.clip(rim, 0, 1), size) * full * press, 0, 1)


def paint(color: np.ndarray, cells: np.ndarray, shares: np.ndarray, names: list[str], style: dict, shine: np.ndarray | None = None, way: np.ndarray | None = None, zoom: int = 1) -> np.ndarray:
    """color = 점을 지운 색, cells = 화소마다의 값, shares = 화소마다 부분들이 차지한 몫(0~1, 이름의 차례대로), shine = 겉에서 튄 빛의 색(color에 든 몫). 주면 명암에서 빼고 반짝임으로만 쓴다. way = 올이 그림 위에서 누운 쪽(Scene.flow가 준 것). comb과 pen이 쓴다. zoom = 칠을 이만큼 키운 종이에 가는 획을 긋는다. 칠한 그림을 준다."""
    p = recipe(style)
    ways, (h, w) = [way_of(p, n) for n in names], color.shape[:2]
    tint = [np.median(cells[..., 4:7][k], 0) if (k := shares[..., i] > 0.8 * shares[..., i].max()).any() else np.zeros(3, "f4") for i in range(len(names))]
    color, cells, shares = sealed(color, cells, shares.astype("f4"), ways)
    drawn = shares                                          # 획은 뭉치기 전에 올이 있던 자리에 긋는다
    color, cells, shares = gathered(color, cells, shares.astype("f4"), ways, way)
    on = cells[..., 3]
    whole = np.maximum(shares.sum(-1, keepdims=True), 1e-3)
    mix = shares / whole
    much = lambda k: sum(mix[..., i] * v[k] for i, v in enumerate(ways)).astype("f4")
    base = np.clip(cells[..., 4:7] / np.maximum(on[..., None], 1e-3), 0, 1)
    n = blur(cells[..., 7:10].astype("f4"), 0.8)
    n /= np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-6)

    if shine is not None:
        color = np.clip(color - shine, 0, None)

    # 1. 명암: 바탕색을 뺀 빛만 읽어 알갱이를 고른다
    air = np.clip(cells[..., 12] / np.maximum(on, 1e-3), 0, 0.95)          # 공기가 가린 몫을 되돌린다
    light = np.clip(color / np.maximum(on * (1 - air), 1e-3)[..., None] / (base + 0.04) @ LUMA, 0, None)
    tight = on > 0.9
    if not tight.any():
        raise LightError("칠할 것이 그림 안에 없습니다.")
    level = middle(middle(np.clip(light / np.percentile(light[tight], 88), 0, 6) ** (1 / 2.2))).astype("f4")
    plain, clean = broad(cells), much("even")
    if clean.any():                                                      # 땀구멍의 그늘은 빛에도 바탕색에도 점으로 남는다
        reach = max(int(max(thickness(shares[..., i]) for i, v in enumerate(ways) if v["even"]) / 25), 4)
        level = level + (unspot(level, reach) - level) * clean
        plain = plain + (unspot(plain, reach) - plain) * clean[..., None]
    for q, group in {q: [i for i, v in enumerate(ways) if v["iron"] == q] for q in {v["iron"] for v in ways} - {0}}.items():
        here = mix[..., group].sum(-1) * tight
        r = thickness(here) * q / 1000
        if r > 0.7:                                                      # 다른 부분의 색은 섞지 않는다
            deep = np.maximum(blur(here.astype("f4"), r), 1e-3)
            flat_ = np.stack([blur((base[..., c] * here).astype("f4"), r) / deep for c in range(3)], -1)
            base = base + (flat_ - base) * here[..., None]
            plain = plain + (np.clip(flat_, 0, 1) ** (1 / 2.2) - plain) * here[..., None]
    fine = sum((mix[..., i] for i, v in enumerate(ways) if v["thin"] and not v["mass"]), np.zeros((h, w), "f4"))        # 올이 섞인 화소는 올의 색이 살과 천에 배어 있다
    if fine.max() > 0.02:
        bare = np.where((fine < 0.02) & tight, 1, 0).astype("f4")
        trust = np.clip(1 - fine * 1.2, 0, 1) * (sum((mix[..., i] for i, v in enumerate(ways) if v["thin"] and v["pen"]), np.zeros((h, w), "f4")) < 0.02)
        level, plain = (x + (y - x) * trust[(...,) + (None,) * (x.ndim - 2)] * (fine > 0.02)[(...,) + (None,) * (x.ndim - 2)]
                        for x, y in ((level, spread(level[..., None], bare, (2, 6))[..., 0]), (plain, spread(plain, bare, (2, 6)))))
    calm = level
    for _ in range(2):                                                   # 색과 면이 다른 곳의 빛은 섞지 않는다
        calm = gather(np.concatenate([np.minimum(calm, 1.5)[..., None] / 0.16, plain / 0.15, n / 0.25], -1), 4, 1.0, 3)[..., 0] * 0.16

    stray = fine                                                         # 획으로 긋지 않고 올 그대로 얹을 것
    stroked = [i for i, v in enumerate(ways) if v["pen"] and way is not None]
    if thin := [i for i in stroked if ways[i]["thin"]]:                   # 성긴 올은 밑만 칠해 두고 나중에 획으로 긋는다
        mix = mix.copy()
        mix[..., thin] = 0
        left = mix.sum(-1, keepdims=True)
        mix = spread(mix / np.maximum(left, 1e-3), (left[..., 0] > 0.3).astype("f4"), (2, 6, 18))
        stray = sum((mix[..., i] for i, v in enumerate(ways) if v["thin"] and not v["mass"]), np.zeros((h, w), "f4"))

    # 2. 부분마다 색을 입힌다
    out, marks, glint = np.zeros((h, w, 3), "f4"), np.zeros((h, w, 3), "f4"), np.zeros((h, w), "f4")
    combed = {}                                                          # 같은 다발의 여러 색이 함께 쓴다
    sizes = [thickness(shares[..., i]) for i in range(len(names))]
    for i, v in enumerate(ways):
        here = mix[..., i:i + 1]
        if here.max() < 0.02:
            continue
        sure = (mix[..., i] > 0.8) & tight
        own = base * (1 - v["even"]) + plain ** 2.2 * v["even"]
        a, b = np.percentile(calm[sure] if sure.sum() > 50 else calm[tight], v["range"])
        b = max(b, DIM ** (1 / 2.2))
        a = min(a, b * 0.6)
        tone = np.clip((calm - a) / (b - a), 0, 1.05)
        glint += here[..., 0] * v["gloss"] * sheen(glare(shine, sure, v) if shine is not None else (level - a) / (b - a), v, sizes[i], sure)
        marks += here * v["pattern"] * (own ** (1 / 2.2) - wide((own ** (1 / 2.2)).astype("f4"), max(sizes[i] / 110, 1.5)))
        if v["by"] == "color":                                           # 올마다의 밝기가 곧 명암이다. 바탕색은 한 가지로 모은다
            bright = brush(np.clip(color, 0, 1) ** (1 / 2.2), here[..., 0] * sizes[i] * v["brush"] / 1000, max(sizes[i] / 400, 0.8)) @ LUMA
            if v["comb"] and way is not None:                                                # 낱올의 알갱이를 다발의 붓결로 모은다
                kin = sum(mix[..., j] for j, o in enumerate(ways) if o is v)                                   # 색이 다른 올도 같은 다발이다
                gray = np.clip(color, 0, 1) ** (1 / 2.2) @ LUMA
                size_ = thickness(kin)
                hold = (kin * (kin > 0.3)).astype("f4")
                if id(v) not in combed:
                    combed[id(v)] = comb(gray, hold, blur(way[..., :2], 1.0), max(size_ * v["comb"] / 1000, 1.5))
                soft = combed[id(v)]
                if v["mass"]:                                            # 다발 안의 잔결도 한 붓으로 고른다
                    soft = brush(np.repeat(soft[..., None], 3, 2), here[..., 0] * size_ * v["mass"] / 1000 * 2, max(size_ / 200, 1.0))[..., 0]
                bright = soft * (1 - v["strand"]) + bright * v["strand"]
            if v["mass"]:                                                # 올의 색이 한 화소에 섞여 있으니 뭉친 덩어리 전체에서 잰다
                sure = (sum(mix[..., j] for j, o in enumerate(ways) if o["mass"]) > 0.8) & tight
            a, b = np.percentile(bright[sure], [2, 98]) if sure.any() else (0, 1)
            tone = np.clip((bright - a) / max(b - a, 1e-4), 0, 1)
            own = np.broadcast_to(tint[i] if v["mass"] else np.median(base[sure], 0) if sure.any() else base.mean((0, 1)), base.shape)
        t = steps(tone, v["cuts"], v["tones"], v["soft"]) * (1 - v["keep"]) + tone * v["keep"]
        t = harden(t, p["contrast"])
        c = np.clip(own ** (1 / 2.2) * v["bright"], 0, 1) * ramp(t, v["shade"])
        gray = c.mean(2, keepdims=True)
        out += np.clip(gray + (c - gray) * v["vivid"], 0, 1) * here

    # 3. 붓질: 가장자리 바깥까지 색을 채운 뒤 칠한다
    thick = thickness(np.clip(sum(shares[..., i] for i, v in enumerate(ways) if v["line"]), 0, 1)) if any(v["line"] for v in ways) else min(h, w)
    fill = spread(out, on, (2, 6, 18))
    size = blur(sum(mix[..., i] * sizes[i] * v["brush"] / 1000 for i, v in enumerate(ways)).astype("f4"), 1.0)
    loose = np.clip(blur(stray.astype("f4"), 1.0) * 4, 0, 1) * (blur(stray.astype("f4"), 2.5) < 0.7)               # 성긴 올은 붓으로 뭉개지 않는다
    size = np.where(loose > 0, size * (1 - loose), size)
    img = brush(fill, np.where(on > 0.01, size, 0), max(thick / 600, 0.8))
    img = np.clip(img + marks * (img.mean(2, keepdims=True) * 1.2 + 0.2) * tight[..., None], 0, 1)

    # 4. 선
    q, air = p["line"], p["air"]
    flat, veil = shares, fine
    threads = [i for i, v in enumerate(ways) if not (v["line"] or v["thin"] or v["mass"]) and sizes[i] < thick / 20]          # 실처럼 가늘고 선을 긋지 않기로 한 부분은 밑의 것을 끊지 않는다
    if threads:
        veil = np.clip(fine + mix[..., threads].sum(-1), 0, 1)
    if veil.max() > 0.02:                                                # 올은 비치는 것으로 보고 그 밑의 부분만으로 경계를 찾는다. 올마다 선이 서면 점무늬가 된다
        under = (shares / np.maximum(whole - veil[..., None] * whole, 0.05)).astype("f4")
        under = spread(np.where(veil[..., None] < 0.7, under, 0), np.where(veil < 0.7, 1, 0).astype("f4"), (2, 6, 18, 54, 162))
        flat = np.stack([np.zeros((h, w), "f4") if i in threads else blur(shares[..., i], 1.0) if v["thin"] and not v["mass"] else under[..., i] * np.clip(on, 0, 1) for i, v in enumerate(ways)], -1)
    even = level
    if thin:                                                             # 드문 올의 그림자는 살의 골이 아니다
        near = np.clip(blur(drawn[..., thin].sum(-1), max(thick / 60, 1.5)) * 12, 0, 1)
        even = level + (blur(level.astype("f4"), max(thick / 40, 2)) - level) * near
    inner, rim = lines(q, cells, flat, ways, np.clip(even, 0, 1.2), n, thick, drawn[..., stroked].sum(-1) if stroked else None)
    inner = inner * (1 - np.clip(blur(fine, 2.5) * 2.5 - 0.5, 0, 1))                                    # 올이 덮은 밑의 경계는 보이지 않는다
    lump = sum((mix[..., i] for i, v in enumerate(ways) if v["mass"]), np.zeros((h, w), "f4"))
    if lump.max() > 0.5:                                                 # 뭉친 덩어리의 둘레는 그 덩어리의 line만큼만 긋는다
        reach = np.clip(blur(lump, max(thick * q["width"] / 1000, 1.0)) * 4, 0, 1)
        inner = inner * (1 - reach * (1 - min(max(v["line"] for v in ways if v["mass"]), 1)))
    edged = {}
    for i, v in enumerate(ways):                                         # 둘레를 세필로 따로 그을 부분들
        if v["edge"]:
            edged.setdefault(repr(v["edge"]), []).append(i)
    for group in edged.values():
        here = mix[..., group].sum(-1) * np.clip(on, 0, 1)
        inner = inner * (1 - np.clip(blur((around(here, np.maximum) - around(here, np.minimum)).astype("f4"), max(thick * q["width"] / 1000, 1)) * 4, 0, 1))
    ink = np.float32(q["ink"]) / 255
    inner = (inner * q["strength"])[..., None]
    img = img * (1 - inner) + np.clip(img * ink, 0, 1) * inner

    # 5. 반짝임, 뒷빛, 공기
    img = 1 - (1 - img) * (1 - glint[..., None])
    edge = np.clip(on - wide(on[..., None].astype("f4"), thick / 90)[..., 0], 0, 1) * 2.2 * tight
    right, up = air["rim_from"]
    img = 1 - (1 - img) * (1 - (edge * np.clip(n[..., 0] * right + n[..., 2] * up, 0, 1) * much("rim"))[..., None] * np.float32(air["rim_color"]) / 255)
    cover = np.clip(on * 1.02, 0, 1)[..., None]
    img = img * cover + (wall(p["back"], h, w) if p["back"] else np.float32(p["paper"]) / 255) * (1 - cover)
    rim = (rim * q["strength"])[..., None]
    img = img * (1 - rim) + np.clip(fill * ink, 0, 1) * rim
    held = mix
    if zoom > 1:
        h, w = h * zoom, w * zoom
        big = lambda a: resize(a.astype("f4"), w, h)
        img, drawn, way, cover, thick = np.clip(big(img), 0, 1), np.clip(big(drawn), 0, 1), None if way is None else big(way), big(cover), thick * zoom
    for group in edged.values():
        if ways[group[0]]["edge"]["fringe"] < 1:                         # 바싹 난 올을 솎는다
            here = big(held[..., group].sum(-1)) if zoom > 1 else held[..., group].sum(-1)
            near = np.clip(blur(here.astype("f4"), max(thickness(here) * 0.2, 1)) * 12, 0, 1)
            fine_ = [i for i in stroked if ways[i]["thin"]]
            drawn = drawn.copy()
            drawn[..., fine_] *= (1 - near * (1 - ways[group[0]]["edge"]["fringe"]))[..., None]
    kinds = {}
    for i in stroked:                                                    # 색이 다른 올도 칠하는 법이 같으면 한 번에 긋는다
        kinds.setdefault(id(ways[i]), []).append(i)
    for j, group in enumerate(kinds.values()):
        v, veil = ways[group[0]], drawn[..., group].sum(-1)
        if veil.max() < 0.15:
            continue
        if v["thin"]:
            own = sum(drawn[..., i:i + 1] * tint[i] for i in group) / np.maximum(veil, 1e-3)[..., None]
            look = np.clip(own ** (1 / 2.2) * v["bright"], 0, 1) * ramp(np.full((h, w), 0.3, "f4"), v["shade"])
        else:
            sure = big(held[..., group].sum(-1)) if zoom > 1 else held[..., group].sum(-1)
            look = base = spread(img, (sure > 0.9).astype("f4"), (2, 6, 18))   # 물감은 덩어리 안쪽에서만 묻힌다
            own = sum(drawn[..., i:i + 1] * tint[i] for i in group) / np.maximum(veil, 1e-3)[..., None]
            dark = np.clip(own ** (1 / 2.2) * v["bright"], 0, 1) * ramp(np.full((h, w), 0.08, "f4"), v["shade"])
            look = look + (dark - look) * v["pen"]["ink"]
            veil = sure * cover[..., 0]                                                  # 올 사이의 빈틈에서 획이 끊기지 않게, 뭉친 덩어리 위에 긋는다
        if v["thin"]:
            under = np.clip(blur(veil.astype("f4"), max(thick / 150, 1.5)), 0, 1)[..., None] * v["pen"]["wash"]
            img = img * (1 - under) + look * under
        if v["pen"]["tip"] and not v["thin"]:
            img = tufts(img, np.clip(veil, 0, 1), way, base, look, v["pen"], thick, 51 + j)
        img = pen(img, np.clip(veil, 0, 1), way, look, v["pen"], thick, 11 + j, bool(v["thin"]))
    for j, group in enumerate(edged.values()):
        v = ways[group[0]]
        here = big(held[..., group].sum(-1)) if zoom > 1 else held[..., group].sum(-1)
        if v["edge"]["ink"]:
            tone = np.float32(v["edge"]["ink"]) / 255
        else:
            dye = held[..., group].reshape(-1, len(group)).sum(0)
            own = sum(dye[k] * tint[i] for k, i in enumerate(group)) / max(dye.sum(), 1e-3)
            tone = np.clip(own ** (1 / 2.2) * v["bright"], 0, 1) * ramp(np.float32([0.08]), v["shade"])[0]
        img = border(img, here * cover[..., 0], cover[..., 0], tone, v["edge"], thickness(here * cover[..., 0]), 31 + j, way if v["mass"] else None)
    y, x = np.mgrid[0:h, 0:w].astype("f4") / np.float32([h, w])[:, None, None]
    if air["warm"]:
        haze = np.exp(-((x - air["warm_at"][0]) / 0.55) ** 2 - ((y - air["warm_at"][1]) / 0.4) ** 2)[..., None] * (1 - 0.72 * cover)
        img = 1 - (1 - img) * (1 - haze * air["warm"] * np.float32(air["warm_color"]) / 255)
    img = img * (1 - air["vignette"] * np.clip(((x - 0.5) / 0.62) ** 2 + ((y - 0.45) / 0.72) ** 2 - 0.45, 0, 1)[..., None])
    gray = img.mean(2, keepdims=True)
    return np.uint8(255 * np.clip(gray + (img - gray) * air["vivid"], 0, 1) + 0.5)
