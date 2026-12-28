"""눈: 홍채가 살짝 들어간 눈알과 그 위를 덮는 맑은 각막, 눈알에 맞춘 눈꺼풀 (ARCHITECTURE.md D-28). 단위는 cm, 앞은 -y."""
from __future__ import annotations

import math

import numpy as np

from . import shape
from .skin import noise, ramp

SIZE = 1.556                 # 아래 숫자들을 잰 눈알의 반지름. 다른 크기면 그만큼 늘이고 줄인다
_IRIS = 0.585                # 홍채 반지름
_DOME = 0.80                 # 각막이 이루는 공의 반지름


def look(yaw: float, pitch: float) -> np.ndarray:
    """눈길. yaw가 +면 그림 왼쪽(-x)을, pitch가 +면 위를 본다(도)."""
    a, b = -math.radians(yaw), -math.radians(pitch)
    return np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]]) @ np.array([[1, 0, 0], [0, math.cos(b), -math.sin(b)], [0, math.sin(b), math.cos(b)]])


def cornea(size: float = 1) -> tuple[np.ndarray, np.ndarray]:
    """각막의 옆모습: 가운데에서 떨어진 거리마다 앞으로 나온 정도. size = 홍채의 배수."""
    r, IRIS, DOME = SIZE, _IRIS * size, _DOME * size
    rho = np.r_[np.linspace(0, IRIS * 1.25, 90), np.linspace(IRIS * 1.27, r * .999, 50)]
    ball = np.sqrt(np.maximum(r * r - rho ** 2, 0))
    rise = math.sqrt(r * r - IRIS ** 2) - math.sqrt(DOME ** 2 - IRIS ** 2) + np.sqrt(np.maximum(DOME ** 2 - rho ** 2, 0))
    return rho, np.where(rho < DOME, .5 * (ball + rise + np.sqrt((ball - rise) ** 2 + .0009)), ball) + .004


def squint(p: np.ndarray, c: np.ndarray, r: float, upper: float, lower: float) -> np.ndarray:
    """눈꺼풀을 눈알을 따라 돌려 조금 감는다(도). 눈꼬리와 눈구석은 그대로 둔다."""
    d = p - c
    far, el = np.linalg.norm(d, axis=1), np.degrees(np.arctan2(d[:, 2], -d[:, 1]))
    w = ramp(far, 1.7 * r, 1.1 * r) * np.clip(1 - (d[:, 0] / (1.12 * r)) ** 2, 0, 1) * (d[:, 1] < 0)
    a = -np.radians(upper) * w * ramp(el, 0, 14) * ramp(el, 75, 30) + np.radians(lower) * w * ramp(el, -2, -14) * ramp(el, -70, -30)
    y, z = d[:, 1], d[:, 2]
    return c + np.stack([d[:, 0], np.cos(a) * y + np.sin(a) * z, np.cos(a) * z - np.sin(a) * y], -1)


def fit_lids(p: np.ndarray, c: np.ndarray, r: float, gaze: np.ndarray, skip: np.ndarray, size: float = 1) -> np.ndarray:
    """눈꺼풀이 눈알 속으로 파고들지 않게 밀어낸다. skip = 밀지 않을 꼭짓점(눈구멍 안쪽)."""
    k, d = r / SIZE, p - c
    far = np.linalg.norm(d, axis=1)
    rho, high = cornea(size)
    want = k * (.03 + np.interp(np.arccos(np.clip(d @ gaze @ [0, -1, 0] / np.maximum(far, 1e-9), -1, 1)), np.arctan2(rho, high), np.hypot(rho, high)))
    m = (far < want * 1.12) & ~skip
    out = p.copy()
    out[m] = c + d[m] / far[m, None] * np.maximum(far, want + np.maximum(far - want, 0) ** 2 / (0.24 * want))[m, None]
    return out


def build(c: np.ndarray, r: float, gaze: np.ndarray, around: int = 360, iris: dict | None = None) -> list[tuple]:
    """눈 하나. [(재질, 자리, 네모, 방향, 색, 유리의 비침)]

    iris = {"size": 홍채의 배수, "pupil": 동공의 배수, "corner": 눈꼬리를 메우는 흰자가 나온 정도(1이 본래, 0이면 없음), "color": [위쪽 색, 아래쪽 색]}. 색이 없으면 실제 갈색 눈이다."""
    own = iris or {}
    size = own.get("size", 1)
    IRIS = _IRIS * size
    rho, outer = cornea(size)
    th = np.linspace(0, 2 * np.pi, around, endpoint=False)
    ball = np.sqrt(np.maximum(SIZE ** 2 - rho ** 2, 0))
    deep = math.sqrt(SIZE ** 2 - IRIS ** 2) - .045
    k = np.clip((rho - IRIS) / .05, 0, 1)
    inner = np.where(rho < IRIS, deep - .05 * (1 - (rho / IRIS) ** 2), (ball - .006) * k + deep * (1 - k))
    back = np.linspace(math.radians(88), math.radians(135), 24)                      # 눈꼬리에서 보이는 눈알의 뒤쪽
    side = np.sign(np.cos(back))
    rho, outer, inner = np.r_[rho, SIZE * np.sin(back)], np.r_[outer, SIZE * np.cos(back) + .004 * side], np.r_[inner, SIZE * np.cos(back) - .006 * side]

    def spun(z):
        return np.stack([rho[:, None] * np.cos(th), -np.repeat(z[:, None], around, 1), rho[:, None] * np.sin(th)], -1).reshape(-1, 3)

    i = np.arange(len(rho) * around).reshape(len(rho), around)
    i = np.c_[i, i[:, :1]]
    q = np.stack([i[1:, :-1], i[1:, 1:], i[:-1, 1:], i[:-1, :-1]], -1).reshape(-1, 4)      # 바깥에서 보아 반시계
    white, iris = spun(inner), colors(spun(inner), np.repeat(rho, around) / size, np.tile(th, len(rho)), own)
    side = np.sign(c[0]) or 1.0
    fill = white / np.linalg.norm(white, axis=1, keepdims=True) * SIZE * .985 + [side * .20 * own.get("corner", 1), -.02 * own.get("corner", 1), 0]      # 눈꼬리의 빈틈을 메우는 흰자
    corner = q[(fill[q, 0] * side).min(1) > .74 * SIZE]

    def put(v, turn=True):
        return c + (v @ gaze.T if turn else v) * (r / SIZE)
    out = []
    for name, v, faces, color, clear, turn in (("eye", fill, corner, np.full_like(fill, .5) * [.95, .66, .56], 0, False), ("eye", white, q, iris, 0, True),
                                               ("cornea", spun(outer), q, np.ones_like(white), .028, True)):
        v = put(v, turn)
        out.append((name, v, faces, shape.normals(q, v), color, clear))
    return out


def colors(p, rho, angle, own: dict):
    IRIS = _IRIS

    def blend(w, a, b):
        return a + np.clip(w, 0, 1)[:, None] * (np.array(b) - a)
    fiber = noise(np.stack([np.cos(angle) * 9, np.sin(angle) * 9, rho * 5], -1) + 40, 4, 3)
    iris = blend(ramp(fiber, -.35, .35), np.array([[.026, .011, .005]]), [.150, .066, .026])
    iris = blend(ramp(rho, IRIS * .62, IRIS * .36) * .75, iris, [.012, .005, .003])
    iris = blend(ramp(rho, IRIS * .80, IRIS), iris, [.008, .006, .005])
    if "color" in own:                                                       # 위에서 아래로 밝아지는 고른 색. 결은 옅게만 남긴다
        top, low = np.array(own["color"], float)
        iris = blend(ramp(np.sin(angle) * rho / IRIS, .45, -.75), top[None], low) * (1 + .12 * fiber)[:, None]
        iris = blend(ramp(rho, IRIS * .84, IRIS * .97), iris, top * .35)
    iris = blend(ramp(rho, .215 * own.get("pupil", 1), .185 * own.get("pupil", 1)), iris, np.array(own["color"][0]) * .12 if "color" in own else [.0008] * 3)
    white = blend(ramp(-p[:, 1], SIZE * .85, 0), np.array([[.56, .50, .43]]), [.50, .33, .26])
    veins = ramp(np.abs(noise(p * 2.6 + noise(p * 2, 2, 6)[:, None], 4, 5)), .03, 0) * (.05 + .5 * ramp(-p[:, 1], SIZE * .85, SIZE * .2))
    return blend(ramp(rho, IRIS * .94, IRIS * 1.10), iris, blend(veins, white, [.42, .09, .06]))
