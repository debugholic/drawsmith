"""하늘빛을 직접 계산한다 (ARCHITECTURE.md D-27). 햇빛이 공기층을 지나며 흩어지는 양을 빛줄기마다 더한다.

공기 분자(파란빛을 많이 흩음), 먼지(해 둘레를 환하게 함), 오존(해 진 뒤 하늘을 파랗게 함)을 따로 셈한다.
두 번 이상 흩어진 빛은 사방으로 고르게 퍼진다고 보고 줄여 셈한다(Hillaire, 2020).
"""
from __future__ import annotations

import math
from functools import lru_cache

import numpy as np

GROUND, TOP = 6360.0, 6460.0                       # 땅과 공기층 끝(km)
WAVES = np.linspace(390, 720, 15)                  # 셈하는 빛의 파장(나노미터)
AIR = 13.558e-3 * (550 / WAVES) ** 4               # 1km에 흩어지는 비율
DUST, SOOT = 3.996e-3, 0.444e-3
OZONE = 0.57e-3 * np.interp(WAVES, [390, 450, 480, 500, 535, 550, 575, 600, 615, 650, 680, 700], [0.01, 0.17, 0.7, 1.2, 2.6, 3.3, 4.7, 5.1, 4.3, 2.4, 1.4, 0.9])


def eye():
    """파장마다의 햇빛을 화면의 빨강·초록·파랑으로 옮기는 표(사람 눈의 반응, CIE 1931 근사식)."""
    g = lambda m, a, b: np.exp(-0.5 * ((WAVES - m) / np.where(WAVES < m, a, b)) ** 2)
    xyz = np.stack([1.056 * g(599.8, 37.9, 31.0) + 0.362 * g(442.0, 16.0, 26.7) - 0.065 * g(501.1, 20.4, 26.2), 0.821 * g(568.8, 46.9, 40.5) + 0.286 * g(530.9, 16.3, 31.1), 1.217 * g(437.0, 11.8, 36.0) + 0.681 * g(459.0, 26.0, 13.8)])
    rgb = np.array([[3.2406, -1.5372, -0.4986], [-0.9689, 1.8758, 0.0415], [0.0557, -0.2040, 1.0570]]) @ (xyz * (WAVES ** -5.0 / (np.exp(1.43878e7 / (WAVES * 5778)) - 1)))
    return (rgb / (np.array([0.2126, 0.7152, 0.0722]) @ rgb).sum()).T


EYE = eye()
FLOOR = 0.25                                       # 땅이 되비추는 비율


class Air:
    def __init__(self, haze=1.5):
        self.haze = haze
        self.h = (np.linspace(0, 1, 48) ** 2 * (TOP - GROUND)).clip(0.001, TOP - GROUND - 0.001)
        self.mu = np.sign(m := np.linspace(-1, 1, 257)) * np.abs(m) ** 2      # 지평선 쪽을 촘촘하게
        self.through = self._through()
        self.spread = self._spread()

    def mix(self, h):
        """높이마다 (분자가 흩는 양, 먼지가 흩는 양, 모두 합쳐 줄어드는 양)."""
        a = np.exp(-h / 8.0)[..., None] * AIR
        d = np.exp(-h / 1.2)[..., None] * DUST * self.haze
        return a, d, a + d * (1 + SOOT / DUST) + np.maximum(0, 1 - np.abs(h - 25) / 15)[..., None] * OZONE

    @staticmethod
    def reach(r, mu):
        """공기층 끝 또는 땅까지의 거리와, 땅에 닿는지."""
        g = r * r * (mu * mu - 1) + GROUND ** 2
        hit = (g >= 0) & (mu < 0)
        return np.where(hit, -r * mu - np.sqrt(np.maximum(g, 0)), -r * mu + np.sqrt(np.maximum(r * r * (mu * mu - 1) + TOP ** 2, 0))), hit

    def _through(self):
        r, mu = np.meshgrid(GROUND + self.h, self.mu, indexing="ij")
        far, hit = self.reach(r, mu)
        n, total = 64, 0
        for i in range(n):
            t = far * ((i + 0.5) / n)
            total = total + self.mix((np.sqrt(r * r + t * t + 2 * r * mu * t) - GROUND).clip(0))[2] * (far / n)[..., None]
        return np.where(hit[..., None], 0, np.exp(-total))

    def table(self, table, h, mu):
        """높이와 해의 높낮이로 표를 읽는다(사이는 이어 준다)."""
        a = np.sqrt((h / (TOP - GROUND)).clip(0, 1)) * (len(self.h) - 1)
        b = (np.sign(mu) * np.sqrt(np.abs(mu)).clip(0, 1) * 0.5 + 0.5) * (len(self.mu) - 1)
        i, j = np.minimum(a.astype(int), len(self.h) - 2), np.minimum(b.astype(int), len(self.mu) - 2)
        s, t = (a - i)[..., None], (b - j)[..., None]
        return (table[i, j] * (1 - t) + table[i, j + 1] * t) * (1 - s) + (table[i + 1, j] * (1 - t) + table[i + 1, j + 1] * t) * s

    def _spread(self):
        """여러 번 흩어진 빛: 높이와 해의 높낮이마다."""
        hs, ms = np.meshgrid(self.h[::4], self.mu[::16], indexing="ij")
        k = np.arange(64)
        z, a = 1 - 2 * (k + 0.5) / 64, k * 2.399963
        d = np.stack([np.sqrt(1 - z * z) * np.cos(a), np.sqrt(1 - z * z) * np.sin(a), z], -1)
        r = GROUND + hs[..., None]
        mu = np.broadcast_to(d[:, 2], hs.shape + (64,))
        sun = np.stack([np.sqrt(1 - ms ** 2), 0 * ms, ms], -1)
        far, hit = self.reach(r, mu)
        light = again = 0
        fade = np.ones(hs.shape + (64, len(WAVES)))
        n = 24
        for i in range(n):
            t = far * ((i + 0.5) / n)
            rr = np.sqrt(r * r + t * t + 2 * r * mu * t)
            up = (r * ms[..., None] + t * (sun[..., None, :] * d).sum(-1)) / rr
            a_, d_, lost = self.mix((rr - GROUND).clip(0))
            step = np.exp(-lost * (far / n)[..., None])
            part = fade * (1 - step) / np.maximum(lost, 1e-9) * (a_ + d_)
            light = light + part * self.table(self.through, rr - GROUND, up) / (4 * np.pi)
            again = again + part
            fade = fade * step
        up = (r * ms[..., None] + far * (sun[..., None, :] * d).sum(-1)) / GROUND
        light = light + np.where(hit[..., None], fade * self.table(self.through, 0 * up, up) * up.clip(0)[..., None] * FLOOR / np.pi, 0)
        full = light.mean(2) / (1 - again.mean(2))
        i = np.linspace(0, full.shape[0] - 1, len(self.h)); j = np.linspace(0, full.shape[1] - 1, len(self.mu))
        full = np.stack([np.stack([np.interp(j, np.arange(full.shape[1]), row) for row in full[..., c]]) for c in range(len(WAVES))], -1)
        return np.stack([np.stack([np.interp(i, np.arange(full.shape[0]), col) for col in full[..., c].T], 1) for c in range(len(WAVES))], -1)

    def look(self, up, sun_up, turn):
        """보는 높이(sin)와 해에서 돌아간 각도마다 하늘의 밝기."""
        r, side = GROUND + 0.05, np.sqrt(1 - up ** 2)
        cos = side * math.sqrt(1 - sun_up ** 2) * np.cos(turn) + up * sun_up
        far, _ = self.reach(r, up)
        g = 0.8
        a_phase = 3 / (16 * np.pi) * (1 + cos ** 2)
        d_phase = 3 / (8 * np.pi) * (1 - g * g) * (1 + cos ** 2) / ((2 + g * g) * (1 + g * g - 2 * g * cos) ** 1.5)
        n, light, fade, last = 40, 0, np.ones(up.shape + (len(WAVES),)), 0.0
        for i in range(n):
            end = ((i + 1) / n) ** 2
            t, step_km = far * ((last + end) / 2), far * (end - last)
            last = end
            rr = np.sqrt(r * r + t * t + 2 * r * up * t)
            s = (r * sun_up + t * cos) / rr
            h = (rr - GROUND).clip(0)
            a_, d_, lost = self.mix(h)
            step = np.exp(-lost * step_km[..., None])
            source = self.table(self.through, h, s) * (a_ * a_phase[..., None] + d_ * d_phase[..., None]) + self.table(self.spread, h, s) * (a_ + d_)
            light = light + fade * source * (1 - step) / np.maximum(lost, 1e-9)
            fade = fade * step
        return np.maximum(light @ EYE, 0)


@lru_cache(maxsize=4)
def sky(height, toward, haze=1.5, gain=1.0, rows=512):
    """해의 높이(도)와 방위(북 0, 동 90)로 하늘 한 장을 만든다. 돌려준 배열은 고치지 않는다. (하늘 그림, 해가 있는 쪽, 햇빛의 세기)"""
    air, e, z = Air(haze), math.radians(height), math.radians(toward)
    sun = np.array([math.sin(z) * math.cos(e), math.cos(z) * math.cos(e), math.sin(e)])
    th = (np.arange(rows // 2) + 0.5) / rows * np.pi
    a = np.linspace(0, np.pi, rows // 4 + 1)
    up, turn = np.meshgrid(np.cos(th), a, indexing="ij")
    half = air.look(up, sun[2], turn)
    # 그림의 가로 자리마다 해에서 돌아간 각도
    across = (0.5 - (np.arange(rows * 2) + 0.5) / (rows * 2)) * 2 * np.pi
    off = np.abs((across - math.atan2(sun[1], sun[0]) + np.pi) % (2 * np.pi) - np.pi) / np.pi * (rows // 4)
    i = np.minimum(off.astype(int), rows // 4 - 1)
    t = (off - i)[None, :, None]
    top = half[:, i] * (1 - t) + half[:, i + 1] * t
    heat = air.table(air.through, np.array(0.05), np.array(sun[2])) @ EYE if height > 0 else np.zeros(3)
    bounce = (top * (np.cos(th) * np.sin(th))[:, None, None]).sum((0, 1)) * (np.pi / rows) ** 2 + heat * max(sun[2], 0)
    low = np.broadcast_to(bounce * FLOOR / np.pi, top.shape)
    return np.concatenate([top, low]).astype("f4") * gain, sun, heat * gain


def studio(lamps: list, back, rows: int = 512) -> np.ndarray:
    """촬영장의 빛 한 장: 고른 배경(back)에 네모난 조명판을 건다. 아주 먼 곳에 둔 판이라 어디서나 같은 쪽에서 비춘다.

    조명판 하나 = {"from": [높이, 방위](도. 해와 같다), "wide": [가로, 세로](도), "color": [빨강, 초록, 파랑], "power": 세기, "soft": 가장자리가 흐려지는 몫 0~1}.
    세기는 판의 밝기다. 판을 넓히면 받는 빛도 그만큼 늘어난다."""
    th, a = np.meshgrid((np.arange(rows) + 0.5) / rows * np.pi, (0.5 - (np.arange(rows * 2) + 0.5) / (rows * 2)) * 2 * np.pi, indexing="ij")
    d = np.stack([np.sin(th) * np.cos(a), np.sin(th) * np.sin(a), np.cos(th)], -1)
    out = np.empty(d.shape, "f4")
    out[:] = back
    for v in lamps:
        e, z = np.radians(v["from"])
        toward = np.array([math.sin(z) * math.cos(e), math.cos(z) * math.cos(e), math.sin(e)])
        side = np.array([math.cos(z), -math.sin(z), 0])
        x, y, far = d @ side, d @ np.cross(toward, side), d @ toward
        soft = max(v.get("soft", 0.15), 0.01)
        on = np.where(far > 1e-6, 1.0, 0.0)
        for k, w in ((x, v["wide"][0]), (y, v["wide"][1])):
            u = np.abs(k) / np.maximum(far, 1e-6) / math.tan(math.radians(w / 2))                  # 판의 가운데 0, 가장자리 1
            t = np.clip((1 - u) / soft, 0, 1)
            on = on * t * t * (3 - 2 * t)
        out += np.float32(on[..., None] * np.array(v.get("color", [1, 1, 1]), float) * v.get("power", 1))
    return out
