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
from .strands import LUMA, comb, smooth, thickness

PART = {"cuts": [0.2, 0.42, 0.62, 0.82], "tones": [0.08, 0.3, 0.52, 0.76, 0.96], "soft": 0.03, "keep": 0.4, "by": "light", "thin": 0, "comb": 0, "strand": 0, "mass": 0, "range": [3, 88], "even": 0, "bright": 1.15,
        "shade": [[0, [80, 80, 80]], [0.5, [175, 175, 175]], [1, [255, 255, 255]]],
        "vivid": 1.05, "brush": 6.5, "gloss": 0, "gloss_from": 1.15, "gloss_soft": 0, "gloss_rough": 0, "pattern": 0, "line": 1, "fold": 0, "valley": 0, "rim": 0}
"""부분 하나를 칠하는 법의 기본값.
cuts = 명암을 끊는 자리(0 = 가장 어두운 곳, 1 = 밝은 곳), tones = 끊긴 단마다의 밝기(cuts보다 하나 많음), soft = 단 사이의 무름, keep = 본래의 부드러운 굴곡을 남기는 몫,
by = 명암을 읽는 곳(light = 받은 빛, color = 바탕색까지 든 밝기. 털처럼 올 하나하나가 명암인 것에 쓴다), thin = 올 사이로 밑이 비치는 성긴 것(1). 밑의 부분에서 올의 색을 걷어 내고, 올 하나하나를 뭉개지 않고 얹는다, comb = 올의 밝기를 결 따라 고르는 길이(부분 두께의 천분율. by가 color일 때), strand = 고른 뒤에도 남길 낱올의 몫(0~1), mass = 튀는 올을 걷고 다발을 덩어리로 뭉치는 폭(부분 두께의 천분율. 0이면 올 그대로),
range = 가장 어두운 곳과 밝은 곳으로 볼 자리(그 부분의 화소를 밝기로 줄 세운 백분율), even = 바탕색의 잔무늬를 지우는 몫(0~1. 땀구멍처럼 그림에서는 얼룩이 되는 것), bright = 바탕색을 밝히는 배수(사진기의 노출처럼, 재질의 본디 색은 눈에 보이는 것보다 어둡다),
shade = 밝기마다 바탕색에 곱하는 색(0~255), vivid = 색의 짙기, brush = 붓의 크기(부분 두께의 천분율), gloss·gloss_from = 반짝임의 세기와 시작하는 밝기, gloss_soft = 반짝임이 퍼지는 폭(부분 두께의 천분율. 0이면 거울처럼 또렷함),
gloss_rough = 겉의 잔 굴곡이 반짝임을 깨는 정도(0~1), pattern = 점과 줄무늬처럼 붓질에 뭉개진 바탕무늬를 되살리는 몫(0~1),
line = 겉과 경계의 선, fold = 접힌 자리의 선, valley = 어두운 골의 선, rim = 가장자리에 걸리는 뒷빛."""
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


def gathered(color: np.ndarray, cells: np.ndarray, shares: np.ndarray, ways: list, way: np.ndarray | None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """mass를 적은 부분의 올을 덩어리로 뭉친다. 반 넘게 덮인 곳은 채우고, 튀어나온 낱올은 걷어 밑의 것이나 빈 종이를 드러낸다."""
    pick = [i for i, v in enumerate(ways) if v["mass"]]
    if not pick or shares[..., pick].max() < 0.5:
        return color, cells, shares
    kin = shares[..., pick].sum(-1)
    size = thickness(kin)
    r = max(size * max(ways[i]["mass"] for i in pick) / 1000, 0.8)
    new = smooth(0.4, 0.6, blur(blur(kin, r), 0.7))[..., None]
    x, k = np.concatenate([color, cells, shares], -1).astype("f4"), 3 + cells.shape[-1]
    far = (2, 6, 18, 54)
    full = np.concatenate([x[..., :k], shares[..., pick] / np.maximum(kin, 1e-3)[..., None]], -1)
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
    global _LIB
    if _LIB is None:
        _LIB = C.CDLL(str(build(Path(__file__).with_name("paint.cpp"))))
    gy, gx = np.gradient(blur(img.mean(2), fine))
    e, f, g = (wide(v[..., None], 4 * fine)[..., 0] for v in (gx * gx, gx * gy, gy * gy))
    lean = np.sqrt((e - g) ** 2 + 4 * f * f) / (e + g + 1e-7) * 0.9
    img, way, lean, size = (np.ascontiguousarray(v, "f4") for v in (img, 0.5 * np.arctan2(2 * f, e - g) + np.pi / 2, lean, size))
    out = np.empty_like(img)
    _LIB.brush(img.shape[1], img.shape[0], ptr(img), ptr(way), ptr(lean), ptr(size), ptr(out), os.cpu_count())
    return out


def lines(q: dict, cells: np.ndarray, shares: np.ndarray, ways: list, level: np.ndarray, n: np.ndarray, thick: float) -> tuple[np.ndarray, np.ndarray]:
    """(안쪽의 선, 바깥 윤곽). 부분이 바뀌는 곳, 앞뒤로 겹친 곳, 접힌 곳, 어두운 골에 긋는다."""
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
    step = smooth(0.0012, 0.004, step)
    part = np.max([(around(s, np.maximum) - around(s, np.minimum)) * min(v["line"], 1) for s, v in zip(np.moveaxis(shares, -1, 0), ways)], 0)
    turn = sum(1 - (n * np.roll(n, 2, a)).sum(-1) for a in (0, 1))
    fold = smooth(0.05, 0.3, turn) * solid * much("fold")
    fine = max(thick / 600, 0.7)
    dent = blur(level, 3 * fine) - blur(level, fine)
    valley = smooth(0.012, 0.075, dent) * solid * much("valley")
    grid = np.random.default_rng(4).random((max(int(h / thick * 7), 1) + 3, max(int(w / thick * 7), 1) + 3))
    press = 1 + q["press"] * (resize(grid, w, h) - 0.5) * 2              # 손의 힘
    inner = np.maximum(step * much("line"), part * solid)
    full = 1.5 + size
    inner = 1 - (1 - np.clip(blur(inner, size) * full * press, 0, 1)) * (1 - np.clip(blur(np.maximum(fold, valley), size * 0.7) * press, 0, 1))
    rim = (around(on, np.maximum) - around(on, np.minimum)) * np.maximum(blur(much("line"), 2), around(much("line"), np.maximum))
    return inner, np.clip(blur(np.clip(rim, 0, 1), size) * full * press, 0, 1)


def paint(color: np.ndarray, cells: np.ndarray, shares: np.ndarray, names: list[str], style: dict, shine: np.ndarray | None = None, way: np.ndarray | None = None) -> np.ndarray:
    """color = 점을 지운 색, cells = 화소마다의 값, shares = 화소마다 부분들이 차지한 몫(0~1, 이름의 차례대로), shine = 겉에서 튄 빛의 색(color에 든 몫). 주면 명암에서 빼고 반짝임으로만 쓴다. way = 올이 그림 위에서 누운 쪽(Scene.flow가 준 것). comb이 쓴다. 칠한 그림을 준다."""
    p = recipe(style)
    ways, (h, w) = [way_of(p, n) for n in names], color.shape[:2]
    tint = [np.median(cells[..., 4:7][k], 0) if (k := shares[..., i] > 0.8 * shares[..., i].max()).any() else np.zeros(3, "f4") for i in range(len(names))]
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
    fine = sum((mix[..., i] for i, v in enumerate(ways) if v["thin"] and not v["mass"]), np.zeros((h, w), "f4"))        # 올이 섞인 화소는 올의 색이 살과 천에 배어 있다
    if fine.max() > 0.02:
        bare = np.where((fine < 0.02) & tight, 1, 0).astype("f4")
        level, plain = (x + (y - x) * np.clip(1 - fine * 1.2, 0, 1)[(...,) + (None,) * (x.ndim - 2)] * (fine > 0.02)[(...,) + (None,) * (x.ndim - 2)]
                        for x, y in ((level, spread(level[..., None], bare, (2, 6))[..., 0]), (plain, spread(plain, bare, (2, 6)))))
    calm = level
    for _ in range(2):                                                   # 색과 면이 다른 곳의 빛은 섞지 않는다
        calm = gather(np.concatenate([np.minimum(calm, 1.5)[..., None] / 0.16, plain / 0.15, n / 0.25], -1), 4, 1.0, 3)[..., 0] * 0.16

    # 2. 부분마다 색을 입힌다
    out, marks, glint = np.zeros((h, w, 3), "f4"), np.zeros((h, w, 3), "f4"), np.zeros((h, w), "f4")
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
                soft = comb(gray, hold, blur(way[..., :2], 1.0), max(size_ * v["comb"] / 1000, 1.5))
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
    loose = np.clip(blur(fine.astype("f4"), 1.0) * 4, 0, 1) * (blur(fine.astype("f4"), 2.5) < 0.7)               # 성긴 올은 붓으로 뭉개지 않는다
    size = np.where(loose > 0, size * (1 - loose), size)
    img = brush(fill, np.where(on > 0.01, size, 0), max(thick / 600, 0.8))
    img = np.clip(img + marks * (img.mean(2, keepdims=True) * 1.2 + 0.2) * tight[..., None], 0, 1)

    # 4. 선
    q, air = p["line"], p["air"]
    flat = shares
    if fine.max() > 0.02:                                                # 올은 비치는 것으로 보고 그 밑의 부분만으로 경계를 찾는다. 올마다 선이 서면 점무늬가 된다
        under = (shares / np.maximum(whole - fine[..., None] * whole, 0.05)).astype("f4")
        under = spread(np.where(fine[..., None] < 0.7, under, 0), np.where(fine < 0.7, 1, 0).astype("f4"), (2, 6, 18, 54, 162))
        flat = np.stack([blur(shares[..., i], 1.0) if v["thin"] and not v["mass"] else under[..., i] * np.clip(on, 0, 1) for i, v in enumerate(ways)], -1)
    inner, rim = lines(q, cells, flat, ways, np.clip(level, 0, 1.2), n, thick)
    inner = inner * (1 - np.clip(blur(fine, 2.5) * 2.5 - 0.5, 0, 1))                                    # 올이 덮은 밑의 경계는 보이지 않는다
    lump = sum((mix[..., i] for i, v in enumerate(ways) if v["mass"]), np.zeros((h, w), "f4"))
    if lump.max() > 0.5:                                                 # 뭉친 덩어리의 둘레는 그 덩어리의 line만큼만 긋는다
        reach = np.clip(blur(lump, max(thick * q["width"] / 1000, 1.0)) * 4, 0, 1)
        inner = inner * (1 - reach * (1 - min(max(v["line"] for v in ways if v["mass"]), 1)))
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
    y, x = np.mgrid[0:h, 0:w].astype("f4") / np.float32([h, w])[:, None, None]
    if air["warm"]:
        haze = np.exp(-((x - air["warm_at"][0]) / 0.55) ** 2 - ((y - air["warm_at"][1]) / 0.4) ** 2)[..., None] * (1 - 0.72 * cover)
        img = 1 - (1 - img) * (1 - haze * air["warm"] * np.float32(air["warm_color"]) / 255)
    img = img * (1 - air["vignette"] * np.clip(((x - 0.5) / 0.62) ** 2 + ((y - 0.45) / 0.72) ** 2 - 0.45, 0, 1)[..., None])
    gray = img.mean(2, keepdims=True)
    return np.uint8(255 * np.clip(gray + (img - gray) * air["vivid"], 0, 1) + 0.5)
