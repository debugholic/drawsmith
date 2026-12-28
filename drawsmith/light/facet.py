"""면을 나누고 붓을 겹치는 채색 (ARCHITECTURE.md D-47). 화풍 파일의 `paint`에 `planes`가 있으면 `paint` 명령이 이 방법으로 칠한다.

무엇을 그렸는지는 묻지 않는다. 화소마다 어느 부분인지, 겉이 어디를 보는지, 빛마다 얼마나 받는지만 본다. 순서는 늘 같다.
빛마다 밝기를 따로 뽑기 → 밝기를 큰 면에서 작은 면으로 거듭 나누기 → 빛의 색으로 더해 밑색 만들기 → 큰 붓에서 작은 붓으로 결 따라 겹치기 → 경계마다 굳기를 달리하기.

빛의 자리는 장면 파일이, 빛의 색과 면과 붓은 화풍 파일이 정한다.

    장면  "lights": [{"name": "lamp", "at": [x, y, z], "wide": 0.4}, {"name": "sky", "even": 1}], "clear": ["glass"]
    화풍  {"format": "drawsmith.style/1", "paint": {"planes": {
              "lights": {"lamp": {"color": [260, 170, 90], "strength": 0.8}, "sky": {"color": [70, 90, 135]}},
              "parts": {"cloth": {"color": [190, 166, 136]}, "*": {}}}}}
"""
from __future__ import annotations

import ctypes as C
import fnmatch
from pathlib import Path

import numpy as np

from . import brush
from .engine import LightError, build, ptr
from .image import blur, resize, wide
from .touch import cover, curve
from .wash import pressed

LIGHT = {"color": [255, 255, 255], "strength": 1.0, "full": 95, "power": 1.0, "most": 1.35, "sizes": [30, 14, 6], "over": 0, "tones": None}
"""빛 하나. color = 빛의 색(255를 넘어도 된다), strength = 세기, full = 이 빛을 다 받았다고 볼 자리(칠한 화소를 밝기로 줄 세운 백분율), power = 밝기의 굽음(1보다 크면 어두운 쪽이 넓어진다), most = 가장 밝은 곳의 한도,
sizes = 이 빛의 밝기를 나눌 면의 크기(그림 폭의 천분율). 큰 것부터 적는다, over = tones로 칠하는 부분에서 밝기에 더하지 않고 이 빛의 색으로 덮는 몫(0~1. 뒤에서 되비치는 둘째 빛),
tones = 덮는 빛이 저마다의 밝기에서 내는 색 [[밝기 0~1, 색], …]. 적지 않으면 color 한 색으로 덮는다. 세게 받은 자리는 누렇고 스치는 자리는 붉은, 한 빛 안의 깊이가 여기서 난다."""
PART = {"color": [180, 180, 180], "size": 1.0, "depth": 0.5, "even": 1.0, "light": {}, "flush": 0, "flush_color": [255, 120, 100], "shade": None, "way": None, "strokes": None, "firm": 0.5, "fade": None, "glow": 0, "round": 0, "loose": 0, "meter": True, "tones": None, "steps": None, "calm": 0, "gloss": None}
"""부분 하나. color = 바탕색, size = 면 크기의 배수(작으면 더 잘게 나눈다), depth = 면끼리의 밝기 차이를 되돌려 주는 몫(0이면 매끄럽게 이어지고, 크면 면이 도드라진다), even = 뽑은 빛의 잔 점을 누르는 폭(폭의 천분율),
light = 빛마다 세기의 배수({"빛 이름": 1.2}), flush = 빛과 그늘이 갈리는 자리에 스미는 빛깔의 세기와 그 색(flush_color), shade = 어두워질수록 옮겨 가는 바탕색 {"color", "most"}(천의 그늘이 제 색으로 어두워지기만 하지 않는다), way = 붓이 가는 쪽 [오른쪽, 아래](없으면 겉의 결을 따른다), strokes = 이 부분만의 붓(없으면 온 그림의 것), firm = 경계를 조이는 정도(0~1),
fade = 멀어질수록 묻히는 색 {"color", "from", "to", "most"}(거리 m), glow = 스스로 내는 밝기(0~1), round = 붓을 겉이 가장 빨리 휘는 쪽으로 돌리는 몫(0~1), loose = 결을 아는 부분의 둘레에서 빠져나온 가는 올의 촘촘함(0이면 없음), meter = 빛의 밝기를 잴 때 이 부분도 보는가(넓은 땅은 뺀다),
tones = 밝기마다의 색 [[밝기 0~1, 색], …]. 적으면 면으로 나누지 않고, 밝기를 몇 단으로 모아(steps) 이 색으로 옮긴다. color와 shade와 flush는 쓰지 않는다. steps = 그 단(STEPS), calm = 그늘의 경계선에서 물결을 펴는 길이(폭의 천분율. 0이면 그대로). 경계의 굳기는 바뀌지 않는다,
gloss = tones로 칠하는 결 있는 부분의 윤기(GLOSS). 적지 않으면 없다."""
GLOSS = {"from": [-0.45, -0.8, 0.4], "tight": 24, "most": 0.5, "color": [150, 158, 180], "wide": 2.5, "reach": 0.25}
"""결에 걸리는 윤기. 빛이 결을 직각으로 스치는 자리에 띠로 선다. from = 윤기를 내는 빛이 있는 쪽 [오른쪽, 아래, 보는 사람 쪽], tight = 띠의 좁음(크면 가늘다), most = 가장 밝은 곳에서 color로 옮겨 가는 몫,
wide = 띠가 가닥마다 끊기지 않게 겉의 방향을 고르는 폭(폭의 천분율), reach = 이 밝기(0~1)보다 어두운 그늘에서는 띠가 스러진다."""
BACK = [0.16, 0.4, 0.66]                         # 덮는 빛(over)을 끊는 자리
STEPS = {"cuts": [0.22, 0.42, 0.62, 0.8], "soft": 0.035, "mix": 0.6, "turn": [0, 0]}
"""tones로 칠할 때의 단. cuts = 밝기를 끊는 자리, soft = 단 사이의 무름, mix = 단으로 모으는 몫(0이면 매끄럽게 이어지고 1이면 단마다 한 색),
turn = 밝기가 이만큼(폭의 천분의 일을 가는 동안) 바뀌는 자리부터 단을 두기 시작해 이만큼에서 다 둔다. [0, 0]이면 어디에나 둔다(느리게 휘는 넓은 면에는 [0.003, 0.01]이 알맞다)."""
STROKES = [{"radius": 5.0, "long": 6, "full": 1.4, "ink": 0.62, "near": 0.15, "edge": 0.16, "easy": 0, "vary": 0.05},
           {"radius": 2.6, "long": 7, "full": 1.6, "ink": 0.58, "near": 0.25, "edge": 0.15, "easy": 0.02, "vary": 0.045},
           {"radius": 1.3, "long": 8, "full": 1.4, "ink": 0.5, "near": 0.4, "edge": 0.15, "easy": 0.03, "vary": 0.03}]
WHOLE = {"lights": {}, "parts": {}, "strokes": STROKES, "keep": 0.35, "turn": 3.0, "bright": 4.8, "soft": 0.18, "gain": 1.12, "back": [235, 235, 235], "half": 0.5}
"""keep = 붓질 뒤에 칠하기 전의 색을 섞는 몫, turn·bright = 겉이 꺾이는 것과 밝기가 바뀌는 것을 얼마나 면의 경계로 볼지, soft·gain = 밝은 곳을 눌러 담는 정도와 전체의 밝기,
back = 뒤의 색, 위에서 아래로 바뀌는 색([[자리 0~1, 색], …]), 또는 그림 파일(화풍 파일이 있는 폴더 기준. 그림의 전체 크기로 본다), half = 빛을 뽑는 크기의 배수(칠은 온 크기로 한다)."""
MEASURE = 0.6                                    # 빛만 읽으려고 모든 것에 칠하는 바탕색
DIM = 0.0004                                     # 다른 빛을 잴 때 두는 하늘. 아주 없으면 엔진이 밝기를 못 고른다
NEARER = 0.015                                   # 올보다 이만큼(m) 가까운 겉은 올을 가린다
SPOTS = 24                                       # 넓은 빛을 나눈 수
LUMA = np.float32([0.3, 0.59, 0.11])
FLOW = 0.24                                      # 경계선을 펴는 셈의 한 걸음. 0.25를 넘으면 값이 튄다
_LIB: C.CDLL | None = None


def library() -> C.CDLL:
    global _LIB
    if _LIB is None:
        _LIB = C.CDLL(str(build(Path(__file__).with_name("facet.cpp"))))
        _LIB.split.argtypes = [C.c_int, C.c_int] + [C.c_void_p] * 3 + [C.c_float] * 3 + [C.c_int] + [C.c_void_p] * 2
    return _LIB


def split(t: np.ndarray, n: np.ndarray, part: np.ndarray, step: float, turn: float = 3.0, light: float = 4.8, rounds: int = 4) -> tuple[np.ndarray, np.ndarray]:
    """겉을 폭이 step 화소쯤인 면으로 나눈다. part = 화소마다 부분의 번호(-1이면 칠하지 않는 곳). (면마다 한 기울기로 편 밝기, 면의 번호)."""
    h, w = t.shape
    t, n, part = np.ascontiguousarray(t, "f4"), np.ascontiguousarray(n, "f4"), np.ascontiguousarray(part, "i4")
    out, own = np.zeros((h, w), "f4"), np.zeros((h, w), "i4")
    library().split(w, h, ptr(t), ptr(n), ptr(part), max(float(step), 2.0), turn, light, rounds, ptr(out), ptr(own))
    return out, own


def recipe(style: dict) -> dict:
    """화풍 파일의 paint.planes를 살피고 빠진 값을 채운다."""
    def fill(base: dict, given, where: str) -> dict:
        if not isinstance(given, dict):
            raise LightError("객체여야 합니다.", where)
        if lost := sorted(set(given) - set(base) - {"note"}):
            raise LightError(f"모르는 항목: {', '.join(lost)}", where)
        return {**base, **given}

    if lost := sorted(set(style["paint"]) - {"planes", "without"}):
        raise LightError(f"planes와 함께 쓸 수 없는 항목: {', '.join(lost)}", "paint")
    p = fill(WHOLE, style["paint"]["planes"], "paint.planes")
    if not p["lights"]:
        raise LightError("빛(lights)이 하나는 있어야 합니다.", "paint.planes.lights")
    p["lights"] = {k: fill(LIGHT, v, f"paint.planes.lights.{k}") for k, v in p["lights"].items()}
    def rising(tones: list, where: str) -> None:
        if len(tones) < 2 or any(a[0] >= b[0] for a, b in zip(tones, tones[1:])):
            raise LightError("tones는 밝기가 커지는 차례로 둘 이상 적습니다.", where)

    for k, v in p["lights"].items():
        if v["tones"] is not None:
            rising(v["tones"], f"paint.planes.lights.{k}.tones")
            if not v["over"]:
                raise LightError("빛의 tones는 over로 덮는 빛에만 씁니다.", f"paint.planes.lights.{k}.tones")
    rest = fill(PART, p["parts"].get("*", {}), "paint.planes.parts.*")
    p["parts"] = {**{k: fill(rest, v, f"paint.planes.parts.{k}") for k, v in p["parts"].items() if k != "*"}, "*": rest}
    for k, v in p["parts"].items():
        if v["tones"] is not None:
            rising(v["tones"], f"paint.planes.parts.{k}.tones")
            v["steps"] = fill(STEPS, v["steps"] or {}, f"paint.planes.parts.{k}.steps")
        if v["gloss"] is not None:
            if v["tones"] is None:
                raise LightError("gloss는 tones로 칠하는 부분에만 씁니다.", f"paint.planes.parts.{k}.gloss")
            v["gloss"] = fill(GLOSS, v["gloss"], f"paint.planes.parts.{k}.gloss")
        if lost := sorted(set(v["light"]) - set(p["lights"])):
            raise LightError(f"lights에 없는 빛: {', '.join(lost)}", f"paint.planes.parts.{k}.light")
    p["without"] = style["paint"].get("without", [])
    return p


def way_of(parts: dict, name: str) -> str:
    """이 이름의 부분을 칠하는 법의 이름. 꼭 맞는 것, 별표로 맞는 것, 나머지의 차례로 찾는다."""
    return name if name in parts else next((k for k in parts if k != "*" and fnmatch.fnmatchcase(name, k)), "*")


def spread(v: dict) -> np.ndarray:
    """빛 하나가 놓인 자리들. wide(m)가 있으면 그만한 공 안에 고르게 흩어, 그림자의 가장자리가 무르게 진다."""
    at = np.array(v["at"], float)
    if not v.get("wide"):
        return at[None]
    i = np.arange(SPOTS) + 0.5
    z, a = 1 - 2 * i / SPOTS, i * np.pi * (3 - np.sqrt(5))
    return at + v["wide"] * np.stack([np.sqrt(1 - z * z) * np.cos(a), np.sqrt(1 - z * z) * np.sin(a), z], 1)


def measure(scene, wanted: list[str], rays: int, scale: float, part, half: float) -> dict:
    """장면에서 칠할 값을 뽑는다. 빛마다 따로 켜서 받은 밝기만 읽는다."""
    given = {v.get("name"): v for v in scene.d.get("lights", [])}
    if lost := [k for k in wanted if k not in given]:
        raise LightError(f"장면의 lights에 없는 빛: {', '.join(lost)}", "lights")
    w, h, cam = scene.view(scale, part)
    small = scene.view(scale * half, part)
    light = scene.load({})
    table = scene.flat({k: (MEASURE,) * 3 for k in scene.used})
    for i, k in enumerate(scene.used):
        if k in scene.d.get("clear", []):
            table["kind"][i] = 1                                        # 빛을 막지 않는다
    light.recolor(table)
    light.sun([0, 0, 1], [0, 0, 0], 0.005)                              # 장면의 해는 끈다. 적어 둔 빛만 하나씩 켠다
    out = {}
    for k in wanted:
        v = given[k]
        spots = spread(v) if "at" in v else []
        light.sky(np.full((64, 128, 3), v.get("even", DIM), "f4"))
        light.night(1.0, [(*q, *[float(v.get("power", 1.0)) / len(spots)] * 3) for q in spots])
        cells = light.render(small[2], small[0], small[1], rays, scene.d.get("bounces", 3))
        out[k] = np.float32(light.calm(cells, scene.d.get("calm", 1.6)) @ LUMA)
    cells = light.render(cam, w, h, 9, 1)
    shares, names = scene.shares(w, h, cam, 9)
    way = scene.flow(w, h, cam, 9)
    aim = scene.corner + scene.across / 2 + scene.down / 2
    axes = np.stack([scene.across / np.linalg.norm(scene.across), scene.down / np.linalg.norm(scene.down), aim / np.linalg.norm(aim)])
    n = np.float32(cells[..., 7:10] @ axes.T)
    n /= np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-6)
    short = lambda a: np.float32(np.float16(a))                            # 남긴 값으로 다시 칠해도 같은 그림이 나오게
    return {"way": short(way), "lights": out, "shares": np.uint8(np.clip(shares, 0, 1) * 255 + 0.5) / np.float32(255), "names": names, "n": short(n), "far": np.float32(np.where(cells[..., 3] > 0.01, cells[..., 11] / np.maximum(cells[..., 3], 1e-3), 1e4))}


def fitted(v: np.ndarray, shares: np.ndarray, r: float) -> np.ndarray:
    """작게 뽑은 밝기를 온 크기로 늘린다. 부분마다 따로 늘려야 옆 부분의 밝기가 경계를 넘어오지 않는다. r = 잔 점을 누르는 폭(작은 그림의 화소), 부분마다."""
    h, w, m = shares.shape
    low = resize(shares, v.shape[1], v.shape[0], smooth=False)
    out = np.zeros((h, w), "f4")
    for i in range(m):
        a = low[..., i]
        if a.max() < 0.02:
            continue
        ys, xs = np.nonzero(a > 0.005)
        pad = int(4 * r[i] + 8)
        y0, y1, x0, x1 = max(ys.min() - pad, 0), min(ys.max() + pad, len(v)), max(xs.min() - pad, 0), min(xs.max() + pad, v.shape[1])
        b = np.clip(a[y0:y1, x0:x1], 0, 1) ** 2
        near = blur(b, r[i])
        c = blur(v[y0:y1, x0:x1] * b, r[i]) / np.maximum(near, 1e-4)
        for s in (2, 5, 12):                                       # 가는 부분의 바깥은 가장 가까운 안쪽 값을 잇는다
            thin = near < 0.05
            more = wide(b, s)
            c = np.where(thin, wide(v[y0:y1, x0:x1] * b, s) / np.maximum(more, 1e-5), c)
            near = np.where(thin, more, near)
        full = np.zeros(v.shape, "f4")
        full[y0:y1, x0:x1] = c
        ky, kx = h / v.shape[0], w / v.shape[1]
        Y0, Y1, X0, X1 = (int(round(q)) for q in (y0 * ky, y1 * ky, x0 * kx, x1 * kx))
        big = resize(c, X1 - X0, Y1 - Y0)
        out[Y0:Y1, X0:X1] += big[: h - Y0, : w - X0] * shares[Y0:Y1, X0:X1, i]
    return np.clip(out / np.maximum(shares.sum(-1), 1e-3), 0, None)


def lit(v: np.ndarray, cells: dict, hard: np.ndarray, sizes, k: float, p: dict, size: np.ndarray, depth: np.ndarray) -> np.ndarray:
    """밝기를 큰 면에서 작은 면으로 거듭 나누어 겹친다. size·depth = 화소마다 면의 배수와 도드라지는 몫."""
    kinds = np.unique(np.round(size[hard >= 0], 3))
    layers = []
    for s in sizes:
        flat = v.copy()
        for q in kinds:                                            # 면의 크기가 다른 부분은 따로 나눈다
            here = np.where(np.abs(size - q) < 1e-2, hard, -1)
            t, _ = split(v, cells["n"], here, s * k * q, p["turn"], p["bright"])
            flat = np.where(here >= 0, t, flat)
        layers.append((s * k, flat))
    share = np.float32([0.55, 0.3, 0.15, 0.08, 0.04][: len(layers)])
    share /= share.sum()
    out = sum(a * blur(t, max(s * 0.05, 0.4)) for a, (s, t) in zip(share, layers[::-1]))
    for a, (s, t) in zip((1.0, 0.75, 0.5, 0.3, 0.2), layers[::-1]):       # 섞느라 무뎌진 면 사이의 차이를 되돌린다
        near = blur(t, s * 0.5)
        out = out + np.clip(t - near, -0.3 * near, 0.3 * near) * depth * a             # 그늘 속의 면이 검은 구멍이 되지 않게
    return np.clip(out, 0, None)


def calm(v: np.ndarray, on: np.ndarray, reach: float) -> np.ndarray:
    """밝기가 같은 줄을 그 줄을 따라서만 편다. 물결치던 그늘의 경계가 한 획처럼 이어지고, 경계의 굳기와 덩어리의 밝기는 남는다. reach = 펴는 길이(화소)."""
    ys, xs = np.nonzero(on)
    if reach < 0.5 or not len(ys):
        return v
    pad, small = int(reach * 2) + 2, max(1, round(reach / 8))
    box = slice(max(ys.min() - pad, 0), ys.max() + pad), slice(max(xs.min() - pad, 0), xs.max() + pad)
    here, m = v[box], on[box].astype("f4")
    h, w = m.shape
    far, fill = m, here * m
    for s in (1.5, 5, 15):                                              # 바깥에 제 밝기를 이어 두어 둘레에서 옆 부분의 밝기를 끌어 오지 않는다
        near = np.maximum(wide(far, s), 1e-4)
        fill = np.where(far > 0.5, fill, wide(fill * far, s) / near)
        far = np.maximum(far, (near > 0.02).astype("f4"))
    q = resize(fill, max(w // small, 8), max(h // small, 8), smooth=False)
    for _ in range(int(np.ceil((reach / small) ** 2 / 2 / FLOW))):
        e = np.pad(q, 1, mode="edge")
        left, right, up, down = e[1:-1, :-2], e[1:-1, 2:], e[:-2, 1:-1], e[2:, 1:-1]
        gx, gy = (right - left) / 2, (down - up) / 2
        both = (e[2:, 2:] + e[:-2, :-2] - e[2:, :-2] - e[:-2, 2:]) / 4
        q = q + FLOW * (gy * gy * (right + left - 2 * q) - 2 * gx * gy * both + gx * gx * (down + up - 2 * q)) / (gx * gx + gy * gy + 1e-7)
    out = v.copy()
    out[box] = here * (1 - m) + resize(q, w, h) * m
    return out


def sheen(cells: dict, light: np.ndarray, k: float, q: dict) -> np.ndarray:
    """결에 걸리는 윤기(0~1). 가닥의 방향 t와, 빛과 눈의 가운데 방향 h가 직각에 가까울수록 밝다(Kajiya-Kay 1989). 뽑은 자료에는 화면 위의 결만 있어, 깊이 쪽은 결이 겉에 누워 있다는 것으로 셈한다."""
    lie = cells.get("way")
    if lie is None:
        return np.zeros(light.shape, "f4")
    c, s, there = (blur(lie[..., i], q["wide"] * k) for i in range(3))
    n = np.stack([blur(cells["n"][..., i], q["wide"] * k) for i in range(3)], -1)
    turn = np.arctan2(s, c) / 2
    t = np.stack([np.cos(turn), np.sin(turn), np.zeros_like(turn)], -1)
    t[..., 2] = -(t * n).sum(-1) / np.minimum(n[..., 2], -0.25)        # 보는 쪽을 향한 겉의 셋째 값은 음수다
    t /= np.linalg.norm(t, axis=-1, keepdims=True)
    from_ = np.float32([*q["from"][:2], -q["from"][2]])
    half = from_ / max(np.linalg.norm(from_), 1e-6) + np.float32([0, 0, -1])
    half /= max(np.linalg.norm(half), 1e-6)
    lit_ = np.clip(light / max(q["reach"], 1e-3) - 1, 0, 1)
    return np.float32(np.clip(1 - (t @ half) ** 2, 0, 1) ** (q["tight"] / 2) * np.clip(there * 2, 0, 1) * lit_ * lit_ * (3 - 2 * lit_))


def stepped(v: np.ndarray, p: dict, k: float = 0) -> np.ndarray:
    """밝기를 몇 단으로 모은다. 단과 단 사이는 soft만큼 푼다. 밝기가 천천히 바뀌는 넓은 면에서는 단을 두지 않는다(turn).
    거기서는 같은 밝기의 줄이 형태가 아니라 작은 굴곡을 따라 헤매어, 까닭 없이 꾸물거리는 선이 된다."""
    ends = np.float32([0, *p["cuts"], 1])
    mid = (ends[1:] + ends[:-1]) / 2
    out = np.full(v.shape, mid[0], "f4")
    for at, a, b in zip(p["cuts"], mid[:-1], mid[1:]):
        t = np.clip((v - at) / max(p["soft"], 1e-3) / 2 + 0.5, 0, 1)
        out += (b - a) * t * t * (3 - 2 * t)
    much = p["mix"]
    if k and p["turn"][1] > 0:
        gy, gx = np.gradient(blur(v, 2 * k))
        t = np.clip((np.hypot(gx, gy) * k - p["turn"][0]) / (p["turn"][1] - p["turn"][0]), 0, 1)
        much = blur((much * t * t * (3 - 2 * t)).astype("f4"), 2 * k)
    return v * (1 - much) + out * much


def paint(cells: dict, style: dict, base: Path = Path(), part=(0, 0, 1, 1), full: dict | None = None, seed: int = 1) -> tuple[np.ndarray, dict]:
    """cells = measure가 준 값. full = 빛마다 다 받았다고 볼 밝기(없으면 이 그림에서 잰다. 한 그림의 부분만 따로 칠할 때 온 그림의 것을 준다). (칠한 그림, 쓴 full)."""
    p = recipe(style)
    shares, n = np.clip(cells["shares"], 0, 1), cells["n"]
    h, w, _ = shares.shape
    k = w / 1000
    parts, find = p["parts"], [way_of(p["parts"], name) for name in cells["names"]]
    group = list(dict.fromkeys(find))
    mix = np.stack([sum(shares[..., i] for i, f in enumerate(find) if f == g) for g in group], -1)
    on = np.clip(mix.sum(-1), 0, 1)
    if on.max() < 0.5:
        raise LightError("칠할 것이 그림 안에 없습니다.")
    unit = mix / np.maximum(mix.sum(-1, keepdims=True), 1e-3)
    hard = np.where(on > 0.5, unit.argmax(-1), -1).astype("i4")
    much = lambda key: np.float32([parts[g][key] for g in group])[np.maximum(hard, 0)]
    solid = hard >= 0
    read = solid & (much("meter") > 0)
    read = read if read.any() else solid
    glow, used, total = unit @ np.float32([parts[g]["glow"] for g in group]), {}, np.zeros((h, w, 3), "f4")
    tone, main, over = np.zeros((h, w), "f4"), np.zeros((h, w), "f4"), []
    toned = [g for g in group if parts[g]["tones"] is not None]
    faces = np.where(np.isin(hard, [group.index(g) for g in toned]), -1, hard)          # tones로 칠하는 부분은 면으로 나누지 않는다
    for name, q in p["lights"].items():
        v = cells["lights"][name]
        v = fitted(v, mix, [parts[g]["even"] * v.shape[1] / 1000 for g in group])
        used[name] = float((full or {}).get(name) or np.percentile(v[read], q["full"]))
        v = np.clip(v / max(used[name], 1e-6), 0, q["most"]) ** q["power"]
        v = lit(v, cells, faces, q["sizes"], k, p, much("size"), much("depth"))
        for i, g in enumerate(group):
            if parts[g]["calm"]:
                v = calm(v, hard == i, parts[g]["calm"] * k)
        v = v * (unit @ np.float32([parts[g]["light"].get(name, 1.0) for g in group]))
        c = np.float32(q["color"]) / 255 * q["strength"]
        total += v[..., None] * c
        tone += v * float(c @ LUMA)
        if q["over"]:
            over.append((v, q))
        else:
            main += v * float(c @ LUMA)
    dye = unit @ (np.float32([parts[g]["color"] for g in group]) / 255) ** 2.2
    if any(parts[g]["shade"] for g in group):
        t = np.clip(1 - tone / max(float(np.percentile(tone[read], 92)), 1e-3), 0, 1)
        t = t * t * (3 - 2 * t)
        for i, g in enumerate(group):
            if f := parts[g]["shade"]:
                dye = dye + ((np.float32(f["color"]) / 255) ** 2.2 - dye) * (t * f.get("most", 1) * unit[..., i])[..., None]
    red = unit @ np.float32([parts[g]["flush"] for g in group])
    if red.max() > 0:                                               # 빛과 그늘이 갈리는 띠에 스미는 빛깔
        t = tone / max(float(np.percentile(tone[solid], 95)), 1e-3) - 0.45
        band = red / (1 + np.exp(np.clip(t / 0.09, -30, 30)))          # 그늘 속에도 남아, 살이 잿빛으로 죽지 않는다
        dye = dye * (1 + band[..., None] * ((unit @ (np.float32([parts[g]["flush_color"] for g in group]) / 255) ** 2.2) * 2 - 1))
    look = dye * (total * (1 - glow[..., None]) + glow[..., None] * 1.6)
    look = np.clip(look / (1 + p["soft"] * look) * p["gain"], 0, 1) ** (1 / 2.2)
    for i, g in enumerate(group):
        if f := parts[g]["fade"]:
            t = np.clip((cells["far"] - f["from"]) / (f["to"] - f["from"]), 0, 1) * f.get("most", 1) * unit[..., i]
            look = look + (np.float32(f["color"]) / 255 - look) * t[..., None]
    for g in toned:
        i, q = group.index(g), parts[g]
        at, table = [t[0] for t in q["tones"]], np.float32([t[1] for t in q["tones"]]) / 255
        t = stepped(np.clip(main, 0, 1), q["steps"], k)
        c = np.stack([np.interp(t, at, table[:, j]) for j in range(3)], -1)
        if q["gloss"]:
            c = c + (np.float32(q["gloss"]["color"]) / 255 - c) * (sheen(cells, main, k, q["gloss"]) * q["gloss"]["most"])[..., None]
        own = table[-2] / max(table[-2].max(), 1e-3)                    # 되비친 빛도 그 부분의 제 색을 조금 머금는다
        for v, f in over:
            much_ = stepped(np.clip(v, 0, 1), {**q["steps"], "cuts": BACK}, k)[..., None] * f["over"] * min(f["strength"], 1)
            dyed = np.float32(f["color"]) / 255 * (0.42 + 0.58 * own)
            if f["tones"]:
                at_, ramp = [t[0] for t in f["tones"]], np.float32([t[1] for t in f["tones"]]) / 255
                dyed = np.stack([np.interp(np.clip(v, 0, 1), at_, ramp[:, j]) for j in range(3)], -1)
            c = c + (dyed - c) * np.clip(much_, 0, 1)
        look = np.where((hard == i)[..., None], c, look)
    look = np.clip(look, 0, 1).astype("f4")

    # 붓질: 부분마다 따로 칠해 옆 부분의 색을 끌고 넘어가지 않는다
    form = brush.along(blur(tone, 3 * k).astype("f4"), n, 16 * k).astype("f4")
    lie = cells.get("way")
    if lie is not None and lie[..., 2].max() > 0.3:                  # 올이나 결이 누운 쪽을 아는 자리는 그쪽으로 긋는다. 결이 엇갈리는 곳은 둘레를 따른다
        c, s, there = (blur(lie[..., q], 1.2 * k) for q in range(3))
        turn = np.arctan2(s, c) / 2
        form = np.where((there > 0.2)[..., None], np.stack([np.cos(turn), np.sin(turn)], -1), form).astype("f4")
    out = np.zeros((h, w, 3), "f4")
    for i, g in enumerate(group):
        a = unit[..., i] * on
        if a.max() < 0.05:
            continue
        ys, xs = np.nonzero(a > 0.02)
        pad = int(24 * k) + 4
        box = slice(max(ys.min() - pad, 0), ys.max() + pad), slice(max(xs.min() - pad, 0), xs.max() + pad)
        b, q = a[box], parts[g]
        own = (b > 0.5).astype("f4")
        if own.sum() < 4:
            out[box] += look[box] * b[..., None]
            continue
        src = look[box]
        done, fill = own, src * own[..., None]
        for s in (1.5, 4, 12):                                      # 붓이 넘어갈 바깥에도 제 색을 채워 둔다
            far = np.maximum(wide(done, s * k), 1e-4)
            fill = np.where(done[..., None] > 0.5, fill, wide(fill * done[..., None], s * k) / far[..., None])
            done = np.maximum(done, (far > 0.02).astype("f4"))
        src = np.where(own[..., None] > 0.5, src, fill).astype("f4")
        way = form[box]
        if q["round"]:
            bend = brush.along(np.zeros_like(b), n[box], 10 * k)
            bend = np.stack([-bend[..., 1], bend[..., 0]], -1)
            bend = bend * np.sign((bend * way).sum(-1, keepdims=True) + 1e-9)
            way = way + (bend - way) * q["round"]
        if q["way"] is not None:
            way = np.broadcast_to(np.float32(q["way"]), way.shape).copy()
            y, x = np.mgrid[box[0].start:box[0].start + len(b), box[1].start:box[1].start + b.shape[1]].astype("f4") / k
            way[..., 1] += 0.12 * np.sin(x * 0.010 + y * 0.024)
        way = way / np.maximum(np.linalg.norm(way, axis=-1, keepdims=True), 1e-6)
        room = (wide(own, 1.5 * k) > 0.02).astype("f4")
        layers = [{**s, "radius": s["radius"] * w / b.shape[1]} for s in (p["strokes"] if q["strokes"] is None else q["strokes"])]        # 붓의 크기는 늘 온 그림의 폭에 견준다
        img = brush.lay(src, src, way.astype("f4"), room, layers, seed + 97 * i)
        img = img * (1 - p["keep"]) + src * p["keep"]
        if q["firm"]:
            y, x = np.mgrid[:len(b), :b.shape[1]].astype("f4") / k
            loose = np.clip(0.5 + 0.6 * np.sin(x * 0.04 + 1 + i) * np.sin(y * 0.034 + 2), 0, 1) * q["firm"] * 2
            img = brush.crisp(img, room, np.clip(loose, 0, 1), turns=5, size=max(0.9 * k, 0.6))
        out[box] += img * b[..., None]
    out = out / np.maximum((unit.sum(-1) * on)[..., None], 1e-3)
    behind = ground(p["back"], base, h, w, part)
    out = out * on[..., None] + behind * (1 - on[..., None])
    for i, g in enumerate(group):
        if parts[g]["loose"] and lie is not None:
            wisps(out, unit[..., i] * on, form, cells["far"], k, parts[g]["loose"], seed + i)
    return np.uint8(np.clip(out, 0, 1) * 255 + 0.5), used


def wisps(img: np.ndarray, own: np.ndarray, way: np.ndarray, far: np.ndarray, k: float, much: float, seed: int) -> None:
    """덩어리의 둘레에서 결을 조금 벗어나 빠져나온 가는 올. 색은 뿌리의 색을 머금고, 더 가까이 있는 것(far)은 가리지 않는다. img를 그 자리에서 고친다."""
    h, w = own.shape
    rim = np.abs(blur(own, 1.5 * k) - 0.5) < 0.18
    ys, xs = np.nonzero(rim)
    rng = np.random.default_rng(seed)
    for i in rng.integers(0, max(len(ys), 1), int(len(ys) / (3 * k) / (14 * k) * much)) if len(ys) else ():
        q, bend, long = np.array([xs[i], ys[i]], float), rng.normal(0, 0.0012), rng.uniform(30, 110) * k
        go = way[ys[i], xs[i]] * (1 if way[ys[i], xs[i]][1] > 0 else -1)                       # 올은 아래로 늘어진다
        lean, path = rng.normal(0, 0.05), []
        q = q - go * long * 0.4
        for n in range(24):
            x, y = int(q[0]), int(q[1])
            if not (0 <= x < w and 0 <= y < h):
                break
            path.append(q.copy())
            if own[y, x] > 0.5:
                d = way[y, x]
                go = go * 0.6 + d * (1 if d @ go > 0 else -1) * 0.4
            a = (lean + bend * n * 8) / 24 * 3
            go = np.array([go[0] * np.cos(a) - go[1] * np.sin(a), go[0] * np.sin(a) + go[1] * np.cos(a)])
            go /= max(np.hypot(*go), 1e-6)
            q = q + go * long / 24
        inside = [p for p in path if own[int(p[1]), int(p[0])] > 0.6]
        if len(path) < 8 or not inside:
            continue
        x, y = inside[len(inside) // 2].astype(int)
        shape = pressed(curve(path, 1.0), (rng.uniform(0.7, 1.7) if rng.random() < 0.85 else rng.uniform(3, 6)) * k, 0.3)            # 가는 올 사이에 다발이 드문드문 섞인다
        x0, y0 = np.clip(shape.min(0).astype(int) - 2, 0, [w, h])
        x1, y1 = np.clip(shape.max(0).astype(int) + 3, 0, [w, h])
        if x1 - x0 < 2 or y1 - y0 < 2:
            continue
        m = cover((y1 - y0, x1 - x0), shape - [x0, y0], 0.3)[..., None] * rng.uniform(0.45, 0.95)
        m = m * (far[y0:y1, x0:x1, None] > far[y, x] - NEARER)
        img[y0:y1, x0:x1] += (img[y, x] * rng.uniform(0.6, 1.25) - img[y0:y1, x0:x1]) * m


def ground(back, base: Path, h: int, w: int, part) -> np.ndarray:
    """뒤에 깔 색이나 그림."""
    if not isinstance(back, str) and isinstance(back[0], list):              # 위에서 아래로 옮겨 가는 색
        y = part[1] + (np.arange(h) + 0.5) / h * (part[3] - part[1])
        ramp = np.stack([np.interp(y, [b[0] for b in back], [b[1][c] / 255 for b in back]) for c in range(3)], -1)
        return np.broadcast_to(np.float32(ramp)[:, None], (h, w, 3))
    if not isinstance(back, str):
        return np.broadcast_to(np.float32(back) / 255, (h, w, 3))
    from PIL import Image
    try:
        img = Image.open(base / back).convert("RGB")
    except OSError:
        raise LightError("뒤에 깔 그림을 열 수 없습니다.", str(base / back)) from None
    W, H = img.size
    x0, y0, x1, y1 = part
    return np.asarray(img.resize((w, h), Image.Resampling.BICUBIC, (x0 * W, y0 * H, x1 * W, y1 * H)), "f4") / 255


def save(path: str, cells: dict, more: dict) -> None:
    np.savez(path, names=cells["names"], shares=np.uint8(cells["shares"] * 255 + 0.5), n=np.float16(cells["n"]), far=cells["far"], **({} if cells.get("way") is None else {"way": np.float16(cells["way"])}), **{f"light:{k}": v for k, v in cells["lights"].items()}, **more)


def load(path: str) -> tuple[dict, dict]:
    """save로 남긴 (칠할 값, 함께 남긴 것)."""
    try:
        z = np.load(path)
        cells = {"names": z["names"].tolist(), "shares": z["shares"] / np.float32(255), "n": np.float32(z["n"]), "far": z["far"], "way": np.float32(z["way"]) if "way" in z.files else None, "lights": {k[6:]: z[k] for k in z.files if k.startswith("light:")}}
    except (OSError, KeyError, ValueError):
        raise LightError("planes 화풍으로 paint --save-cells를 해 남긴 파일이 아닙니다.", path) from None
    return cells, {k: z[k] for k in ("part", "full", "marks", "rings", "skin") if k in z.files}
