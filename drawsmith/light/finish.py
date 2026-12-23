"""빛 엔진이 낸 값을 그림으로 바꾼다 (ARCHITECTURE.md D-27). 다시 뽑지 않고 이 단계만 되풀이할 수 있다."""
from __future__ import annotations

import numpy as np

from . import form
from .engine import Light, gather
from .form import ramp
from .image import blur, middle, resize, wide

LUMA = np.float32([0.2126, 0.7152, 0.0722])
STYLES = ("photo", "drawing", "tone", "shape")


def develop(p: dict, c: np.ndarray, zoom: float) -> np.ndarray:
    """사진기의 밝기 곡선, 렌즈의 흐림, 필름 입자."""
    k, (h, w) = np.float32(p["curve"]), c.shape[:2]
    o = 255 * np.power(np.maximum(1 - np.exp(-np.maximum(c, 0) * np.exp(k[:, 0] + np.float32(p["balance"]))), 0), np.exp(k[:, 1]) * p["grade"])
    o = blur(o.astype("f4"), p["soft"] * zoom)
    if p["grain"] > 0:
        o = o + blur(np.random.default_rng(1).normal(0, p["grain"], (h, w, 1)).astype("f4"), 0.6)
    return np.uint8(np.clip(o, 0, 255))


def clouds(scene, d: np.ndarray, sky: np.ndarray, whole: float, soft: float) -> np.ndarray:
    """하늘에 구름을 띄운다."""
    p, (h, w) = scene.photo, d.shape[:2]
    half = resize(d, w // 2, h // 2, smooth=False) if w > 960 else d.astype("f4")
    up = np.maximum(half[..., 2], 1e-4)
    ray = half.copy()
    ray[..., 2] = up
    sun = scene.sun if scene.sun is not None else np.array([0, 0, 1.0])
    q = blur(Light().clouds(ray, sun * [1, 1, 0] + [0, 0, max(sun[2], 0.1)], 0.0), 0.7)
    q = q * (np.clip((up - 0.022) / 0.07, 0, 1) ** 1.3 * np.exp(-1500 / up / 42000))[..., None]
    q = np.clip(resize(q, w, h), 0, 1)
    q = blur(q, soft / 2) if soft > 0.5 else q                # 렌즈가 흐리는 만큼 구름도 흐리게
    cover, bright = q[..., :1], q[..., 1:]
    lit = bright * np.float32(p["cloud_sun"]) + (cover - bright).clip(0) * np.float32(p["cloud_shade"]) * 0.62
    return sky * (1 - cover * p["clouds"]) + lit * whole * p["clouds"]


def zoom_of(scene, w: int, part) -> float:
    """장면 파일에 적힌 크기의 몇 배로 뽑은 그림인가."""
    return w / (scene.size[0] * (part[2] - part[0]))


def expose(scene, color: np.ndarray, cells: np.ndarray, part) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """계산한 하늘을 뒤에 깔고, 먼 것일수록 공기에 묻히게 하고, 밝기를 맞춘다. (색, 하늘만, 공기의 색, 쓴 밝기). 색은 모두 밝기를 맞춘 것"""
    p, (h, w), d = scene.photo, color.shape[:2], scene.rays(color.shape[1], color.shape[0], part)
    level = d * [1, 1, 0] + [0, 0, 0.012]
    level /= np.linalg.norm(level, axis=-1, keepdims=True)
    air = scene.sky_at(level) * np.float32([0.92, 0.97, 1.05])   # 지평선 바로 위의 하늘빛이 공기의 색이 된다
    sky = scene.sky_at(np.where(d[..., 2:] < 0.004, level, d))
    if p["clouds"]:
        t = np.linspace(0.02, 0.35, 32)
        whole = float(scene.sky_at(np.stack([0 * t, np.cos(t), np.sin(t)], -1)[None]).mean())
        lens = scene.d["camera"].get("lens", 0) / scene.d["camera"].get("focus", 1)
        sky = clouds(scene, d, sky, whole, lens * h / (np.linalg.norm(scene.down) * (part[3] - part[1])))
    c = (color + air * cells[..., 12:13] + sky * (1 - cells[..., 3:4])).astype("f4")
    gain = p["gain"] if p["gain"] is not None else float(p["key"] / max(np.percentile(c[..., 1], 62), 1e-6))
    return c * gain, sky * gain, air * gain, gain


def photo(scene, color: np.ndarray, cells: np.ndarray, part) -> tuple[np.ndarray, float]:
    """사진처럼. (그림, 쓴 밝기)"""
    c, _, _, gain = expose(scene, color, cells, part)
    p, zoom = scene.photo, zoom_of(scene, color.shape[1], part)
    return develop(p, bloom(c, c, scene.size[0] * zoom), zoom), gain


def bloom(img: np.ndarray, c: np.ndarray, full: float) -> np.ndarray:
    """c에서 아주 밝은 빛을 img의 둘레로 번지게 한다. full = 온 그림의 너비."""
    over = np.maximum(c - 1.6, 0)
    return img + blur(over, full / 500) * 0.35 + wide(over, full / 120) * 0.10 if over.any() else img


def lighting(color: np.ndarray, cells: np.ndarray) -> np.ndarray:
    """받은 빛의 색과 양. 공기가 가린 몫을 되돌리고 바탕색과 겉에서 튀는 몫(0.04)으로 나눈다."""
    near = color / np.maximum(1 - cells[..., 12:13] / np.maximum(cells[..., 3:4], 1e-3), 0.05)
    return (near / (cells[..., 4:7] + 0.04)).astype("f4")


def received(color: np.ndarray, cells: np.ndarray) -> np.ndarray:
    return middle(lighting(color, cells) @ LUMA)


def tone(color: np.ndarray, cells: np.ndarray) -> np.ndarray:
    """명암만. 색을 뺀 빛의 밝고 어두움. 밝기는 그림 안에서 맞춘다."""
    light, on = received(color, cells), cells[..., 3] > 0.5
    full = np.percentile(light[on], 98) if on.any() else 1.0
    v = 255 * (1 - np.exp(-2 * light / max(full, 1e-6))) ** (1 / 1.7)
    return np.repeat(np.uint8(np.where(on, v, 236))[..., None], 3, -1)


def shape(cells: np.ndarray) -> np.ndarray:
    """모양만. 재질 없이 한쪽에서 고르게 비춘다."""
    s = np.clip(cells[..., 7:10] @ np.float32([-0.45, -0.75, 0.48]), 0, 1)
    v = 255 * np.clip((0.16 + 0.62 * s) * cells[..., 3] + 0.86 * (1 - cells[..., 3]), 0, 1) ** (1 / 2.2)
    return np.repeat(np.uint8(v)[..., None], 3, -1)


def slope(img: np.ndarray) -> np.ndarray:
    """이웃과의 차이(칸을 모두 합친 크기). 화소 하나를 건너 잰다."""
    p = np.pad(img, [(1, 1), (1, 1)] + [(0, 0)] * (img.ndim - 2), mode="edge")
    x, y = p[1:-1, 2:] - p[1:-1, :-2], p[2:, 1:-1] - p[:-2, 1:-1]
    return np.sqrt((x * x + y * y).reshape(*img.shape[:2], -1).sum(-1))


def ink(p: dict, paint: np.ndarray, cells: np.ndarray, zoom: float) -> np.ndarray:
    """선: 겉 윤곽, 앞뒤로 겹친 곳, 면이 꺾인 곳, 색이 바뀌는 곳. 잎처럼 선이 뭉치는 곳은 솎는다."""
    far = np.where(cells[..., 3] > 0.5, np.log(np.maximum(cells[..., 11], 1e-3)), 9)
    line = np.maximum.reduce([ramp(slope(cells[..., 3]), 0.3, 0.8), ramp(slope(far), 0.05, 0.15), ramp(slope(cells[..., 7:10]), 0.45, 1.1), ramp(slope(paint), 0.12, 0.35)])
    crowd = wide(line, 6 * zoom)
    return blur((line * (1 - 0.85 * ramp(crowd, 0.35, 0.7))).astype("f4"), 0.55 * max(zoom, 0.5)) * p["line"]


def broad(cells: np.ndarray) -> np.ndarray:
    """잔무늬를 지우고 넓은 면으로 모은 바탕색(0~1, 눈에 보이는 밝기)."""
    paint = np.clip(cells[..., 4:7] / np.maximum(cells[..., 3:4], 1e-3), 0, 1) ** (1 / 2.2)
    for _ in range(3):
        paint = gather(paint, 4, 0.1, 4)
    return paint


def drawing(scene, color: np.ndarray, cells: np.ndarray, part) -> tuple[np.ndarray, float]:
    """그림처럼. 색은 넓은 면으로 모으고, 빛은 몇 단으로 끊고, 윤곽에 선을 긋는다. 단마다의 색은 그 자리가 받은 빛에서 온다. (그림, 쓴 밝기)"""
    p, k = scene.drawing, scene.drawing["fine"]
    line = None
    if k > 1:                                                                           # 촘촘히 뽑은 것을 줄인다. 선은 줄이기 전에 그어야 또렷하다
        even = np.concatenate([cells[..., :3], blur(cells[..., 3:4], 1.0), cells[..., 4:]], -1)      # 화소마다 쏜 빛이 적어 들쭉날쭉한 지평선 같은 가장자리를 고른다
        line = ink(p, broad(cells), even, zoom_of(scene, color.shape[1], part) / k)
        w, h = max(color.shape[1] // k, 1), max(color.shape[0] // k, 1)
        color, cells, line = (resize(v, w, h, smooth=False) for v in (color, cells, line))
        line = np.minimum(line * 1.5, p["line"])                                        # 줄이며 옅어진 만큼 되살린다
    zoom, on = zoom_of(scene, color.shape[1], part), cells[..., 3:4]
    whole, sky, air, gain = expose(scene, color, cells, part)
    paint = broad(cells)
    line = (ink(p, paint, cells, zoom) if line is None else line)[..., None]

    level = np.log(received(color, cells) + 1e-4)[..., None] / 0.6
    for _ in range(2):                                                                  # 색과 면이 다른 곳의 빛은 섞지 않는다
        level = gather(np.concatenate([level, paint / 0.15, cells[..., 7:10] / 0.8], -1), 6, 1.0, 4)[..., :1]
    level, light, inside = level[..., 0] * 0.6, lighting(color, cells), on[..., 0] > 0.9
    low, high = np.percentile(level[inside], [15, 80]) if inside.any() else (-1.0, 0.0)
    cuts = [low + (high - low) * t for t in p["cuts"]] + [high + 1.2]                 # 마지막 단은 등불처럼 저 혼자 밝은 곳
    band, shades, tone = np.digitize(level, cuts), [], 0
    for i in range(len(cuts) + 1):
        here = inside & (band == i)
        shades.append(np.median(light[here], 0) if here.sum() > 20 else shades[-1] if shades else np.ones(3, "f4"))
    shades = [np.maximum(c * p["tint"] + (c @ LUMA) * (1 - p["tint"]), 1e-6) for c in shades]
    lit = shades[-2]                                                                    # 등불을 뺀 가장 밝은 단
    for i, shade in enumerate(shades):
        if shade @ LUMA < lit @ LUMA:                                                   # 그늘의 밝기와 색을 밝은 단 쪽으로 끌어당긴다
            shade = shade ** p["depth"] * lit ** (1 - p["depth"])
        step = ramp(level, cuts[i - 1] - 0.05, cuts[i - 1] + 0.05)[..., None] if i else 1.0
        tone = shade * step + tone * (1 - step)
    thin = np.clip(cells[..., 12:13] / np.maximum(on, 1e-3), 0, 1)                     # 멀수록 공기빛에 묻히고 선도 옅다
    flat = (paint ** 2.2 + 0.04) * tone * gain * p["light"] * (1 - thin) + air * thin
    back = gather(sky.astype("f4"), 6, 0.05, 6)
    img = develop({**scene.photo, "soft": 0, "grain": 0}, bloom(flat * on + back * (1 - on), whole, scene.size[0] * zoom), 1) / np.float32(255)
    gray = (img @ LUMA)[..., None]
    img = gray + (img - gray) * (1 + (p["vivid"] - 1) * on)
    if p["form"] or p["fold"]:                                                          # 몸을 따로 다룬다
        right, down, sun = scene.axes()
        body, mm = form.alone(cells, *scene.bodies(cells, part)), scene.grain(len(cells), part)
    if p["form"]:
        lit = form.shade(body, received(color, cells), sun, mm, right, down)[..., None]
        solid = np.clip(paint ** 2.2 * 1.45 * (form.DARK + (form.LIT - form.DARK) * lit), 0, 1) ** (1 / 2.2)
        img = img + (solid - img) * p["form"] * body[..., 3:4] * (1 - thin)
    line = line * (1 - thin) ** 2
    if p["form"] or p["fold"]:                                                          # 몸의 선은 한 획으로 다시 긋는다. 빛깔은 그 자리의 살색을 짙게 한 것이라, 그늘에서는 그늘보다 짙다
        fold, rim = (v[..., None] * (1 - thin) ** 2 for v in form.lines(body, mm, 3.36 * zoom, sun, right, down))
        skin = np.maximum(blur(body[..., 3:4].astype("f4"), 2.0), body[..., 3:4])
        colors = ramp(wide(slope(paint)[..., None], 1.5), 0.04, 0.10) * p["line"]                # 눈처럼 바탕색이 갈리는 잔 선만 남긴다
        line = line * (1 - ramp(skin, 0.02, 0.1)) + np.minimum(line, colors) * ramp(blur(body[..., 3:4].astype("f4"), 2.0), 0.9, 0.99) * (1 - rim)
        near = blur(np.concatenate([img * body[..., 3:4], body[..., 3:4]], -1).astype("f4"), 2.0)              # 윤곽은 몸 밖에도 걸치므로 가장 가까운 살이나 천의 색을 끌어온다
        for mark, tone in ((rim * p["line"], near[..., :3] / np.maximum(near[..., 3:], 1e-3)), (fold * p["fold"], img)):
            img = img * (1 - mark) + tone * form.INK * mark
    return np.uint8(255 * np.clip(img * (1 - line) + np.float32(p["ink"]) / 255 * line, 0, 1)), gain


def finish(scene, style: str, color: np.ndarray, cells: np.ndarray, part) -> tuple[np.ndarray, dict]:
    if style == "photo":
        img, gain = photo(scene, color, cells, part)
        return img, {"gain": round(gain, 4)}
    if style == "drawing":
        img, gain = drawing(scene, color, cells, part)
        return img, {"gain": round(gain, 4)}
    return (tone(color, cells) if style == "tone" else shape(cells)), {}
