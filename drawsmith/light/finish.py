"""빛 엔진이 낸 값을 그림으로 바꾼다 (ARCHITECTURE.md D-27). 다시 뽑지 않고 이 단계만 되풀이할 수 있다."""
from __future__ import annotations

import numpy as np

from .engine import Light
from .image import blur, middle, resize

LUMA = np.float32([0.2126, 0.7152, 0.0722])
STYLES = ("photo", "tone", "shape")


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


def photo(scene, color: np.ndarray, cells: np.ndarray, part) -> tuple[np.ndarray, float]:
    """사진처럼. 계산한 하늘을 뒤에 깔고, 먼 것일수록 공기에 묻히게 하고, 밝기를 맞춘다. (그림, 쓴 밝기)"""
    p, (h, w), d = scene.photo, color.shape[:2], scene.rays(color.shape[1], color.shape[0], part)
    zoom = w / (scene.size[0] * (part[2] - part[0]))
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
    c = c * gain
    over, full = np.maximum(c - 1.6, 0), scene.size[0] * zoom       # 아주 밝은 빛은 둘레로 번진다
    if over.any():
        c = c + blur(over, full / 500) * 0.35 + wide(over, full / 120) * 0.10
    return develop(p, c, zoom), gain


def wide(img: np.ndarray, sigma: float) -> np.ndarray:
    """넓은 흐림은 작게 줄여 셈하고 다시 늘린다."""
    k = int(sigma // 3)
    h, w = img.shape[:2]
    if k < 2 or min(h, w) < 8 * k:
        return blur(img, sigma)
    return resize(blur(resize(img, w // k, h // k, smooth=False), sigma / k), w, h)


def received(color: np.ndarray, cells: np.ndarray) -> np.ndarray:
    """받은 빛의 양. 공기가 가린 몫을 되돌리고 바탕색과 겉에서 튀는 몫(0.04)으로 나눈다."""
    near = color / np.maximum(1 - cells[..., 12:13] / np.maximum(cells[..., 3:4], 1e-3), 0.05)
    return middle(((near / (cells[..., 4:7] + 0.04)) @ LUMA).astype("f4"))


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


def finish(scene, style: str, color: np.ndarray, cells: np.ndarray, part) -> tuple[np.ndarray, dict]:
    if style == "photo":
        img, gain = photo(scene, color, cells, part)
        return img, {"gain": round(gain, 4)}
    return (tone(color, cells) if style == "tone" else shape(cells)), {}
