"""사람 살갗의 색과 살결 (ARCHITECTURE.md D-27). 얼굴이든 몸이든 사람이면 모두 이것을 쓴다(자리의 단위는 cm, 앞은 -y, 위는 +z).

    who = skin.who("fair")  또는  skin.who({"like": "fair", "freckle": 3})      # surface.py의 이름에서 몇 값만 바꾼다
    color, feel = skin.face(p, n, marks, seed, who)     # 얼굴: 기준점 68개를 알면 자리마다 핏기, 기름기, 모공이 다르다
    color, feel = skin.body(p, seed, who)               # 몸: 기준점이 없는 곳
    push = skin.lipfolds(p, marks, lips, seed)          # 입술 잔주름의 높낮이(cm)

feel = 꼭짓점마다 (기름기, 모공, 잔금, 0). 재질의 kind가 "skin"인 면에 values로 넘기면 빛 엔진이 살결을 새긴다.
색은 물감처럼 섞지 않고, 겉의 갈색 색소(melanin)와 속의 피(blood)가 빛을 얼마나 먹는지로 셈한다.
"""
from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from .engine import LightError, Points
from .surface import SKINS

BARE = np.array([.74, .62, .53])          # 색소도 피도 없는 살
MELANIN = np.array([.42, .86, 1.45])      # 색소가 먹는 빛(빨강, 초록, 파랑)
DEEP = np.array([.76, 1.00, 1.26])         # 살이 짙어지며 늘어나는 색소. 덜 붉고 더 고르게 먹는다
BLOOD = np.array([.10, .92, .78])         # 피가 먹는 빛
SPREAD = (.0006, .00034, .000215)         # 살 안에서 빛이 번지는 거리(m, 빨강·초록·파랑). 볼에서 잰 값: Weyrich 2006, 표 1


def who(want="tan") -> dict:
    """이름, 또는 {"like": 이름, 바꿀 값}. 빠진 값은 tan에서 가져온다."""
    more = {"like": want} if isinstance(want, str) else dict(want)
    like = more.pop("like", "tan")
    if like not in SKINS:
        raise LightError(f"살갗은 {', '.join(SKINS)} 가운데 하나여야 합니다: {like!r}", "skin")
    if lost := set(more) - set(SKINS["tan"]):
        raise LightError(f"모르는 항목: {', '.join(sorted(lost))}", "skin")
    return {**SKINS["tan"], **SKINS[like], **more}


def warnings(name: str, material: dict, calm: float) -> list[str]:
    """밀랍이나 플라스틱처럼 보이게 하는 값을 미리 알린다."""
    out, wide = [], max(a / b for a, b in zip(material["under"], SPREAD))
    if wide > 2:
        out.append(f"재질 {name}: 빛이 살 안에서 실측보다 {wide:.1f}배 넓게 번져 밀랍처럼 보임(under)")
    if material["shine"] > .055:
        out.append(f"재질 {name}: 겉에서 튀는 빛이 많아 비닐처럼 보임(shine, 살은 .03~.05)")
    if calm > 2:
        out.append(f"점 지우기 {calm}: 모공까지 지워짐(calm, 살이 가까우면 1.7 아래)")
    return out


def ramp(x, a, b):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def noise(p, octaves=1, seed=0):
    """자리마다 부드러운 무작위 값(-1~1). 점이 많으면 나누어 함께 셈한다(값은 같다)."""
    g, p = np.random.default_rng(seed).random((32, 32, 32)).astype("f4"), np.asarray(p, "f4")
    parts = np.array_split(p, max(len(p) // 60000, 1))
    with ThreadPoolExecutor(min(len(parts), os.cpu_count() or 1)) as many:
        return np.concatenate(list(many.map(lambda q: _noise(g, q, octaves), parts)))


def _noise(g, p, octaves):
    out, size, total = 0, 1.0, 0
    for _ in range(octaves):
        i = np.floor(p).astype(int)
        f = p - i
        f, i, s = f * f * (3 - 2 * f), i % 32, 0
        j = (i + 1) % 32
        for a, wa in ((i[:, 0], 1 - f[:, 0]), (j[:, 0], f[:, 0])):
            for b, wb in ((i[:, 1], 1 - f[:, 1]), (j[:, 1], f[:, 1])):
                for c, wc in ((i[:, 2], 1 - f[:, 2]), (j[:, 2], f[:, 2])):
                    s = s + wa * wb * wc * g[a, b, c]
        out, total, size, p = out + size * (2 * s - 1), total + size, size * 0.6, p * 2.03 + 7.7
    return out / total


def tone(melanin, blood):
    light = np.minimum(melanin, .75)
    return BARE * np.exp(-light[:, None] * MELANIN - (melanin - light)[:, None] * DEEP - blood[:, None] * BLOOD)


def spots(p, r, count, small, big, among):
    """흩뿌린 점. among = 점이 앉을 수 있는 꼭짓점."""
    at, size, dark = p[r.choice(among, count)], r.uniform(small, big, count), r.uniform(.3, 1, count)
    d, i = Points(at).near(p, far=3 * big)
    on = np.isfinite(d)
    out = np.zeros(len(p))
    out[on] = dark[i[on]] * np.exp(-(d[on] / size[i[on]]) ** 2)
    return out


def face(p, n, marks, seed=0, who=SKINS["tan"], beard=None, lips=None):
    """who = who()가 준 살갗, beard·lips = 꼭짓점마다 수염과 입술인 정도(0~1)."""
    r, lm, tan, flush, many = np.random.default_rng(seed), marks, who["tan"], who["flush"], who["freckle"]
    x, y, z = p.T
    zero = np.zeros(len(p))
    beard, lips = zero if beard is None else beard, zero if lips is None else lips
    ahead = np.where((n[:, 1] < .3) & (y < 0))[0]
    tree = Points(p[ahead][:, [0, 2]])

    def on(a, b):
        c = p[ahead[tree.near([[a, b]], 12)[1][0]]]
        return c[c[:, 1].argmin()]

    def near(c, rx, rz=None):
        rz = rz or rx
        return np.exp(-(((p - c) / [rx, 1.6 * max(rx, rz), rz]) ** 2).sum(1))

    nose, tip, chin, brow = lm[30], lm[33], lm[8], (lm[21] + lm[22]) / 2
    cheeks = [on(s * 4.2, nose[2] - .2) for s in (1, -1)]
    cheek = sum(near(c, 2.3, 1.9) for c in cheeks)
    side = lm[[0, 16]].mean(0)
    ears = np.clip(np.abs(x) - np.abs(lm[[0, 16], 0]).mean() + .16, 0, 1) * ramp(np.abs(z - side[2] + .7), 4.4, 2.6) * ramp(np.abs(y - side[1] - 3.7), 4.4, 2.6)
    wings = near(lm[31], .55) + near(lm[35], .55)
    bulb, bridge, forehead = near(nose, 1.25, 1.1), near(lm[28], .9, 1.6), near(brow + [0, .3, 2.6], 4.2, 1.9)
    eyes = [(lm[a] + lm[b]) / 2 for a, b in ((36, 39), (42, 45))]
    under, lids = sum(near(c + [0, 0, -1.0], 1.5, .60) for c in eyes), sum(near(c + [0, 0, .65], 1.7, .55) for c in eyes)

    # 핏기: 코끝·콧방울·볼·귀·턱이 붉고, 이마와 눈 밑 바깥은 노르스름하다. 크고 작은 얼룩이 겹친다
    patch, blot, grain = noise(p * .55, 3, seed + 1), noise(p * 1.9, 3, seed + 2), noise(p * 7, 3, seed + 3)
    blood = flush + .30 * cheek + .34 * bulb + .30 * wings + .30 * ears + .13 * near(chin + [0, 0, .7], 1.5, 1.0) + .10 * lids - .09 * forehead - .05 * bridge
    blood = blood * (1 + who["patch"] * (.38 * patch + .42 * blot + .34 * grain))
    vein = np.exp(-(noise(p * 2.4 + .5 * noise(p * 3, 2, seed + 9)[:, None], 3, seed + 4) / .035) ** 2)      # 코 옆과 볼의 실핏줄
    blood = blood + vein * .16 * np.clip(wings + .55 * cheek + .5 * bulb, 0, 1)
    blood = blood + .55 * spots(p, r, 16, .07, .17, ahead)                                                    # 불그스름한 뾰루지 자국

    # 색소: 볕을 받은 이마·코·광대가 짙다. 눈 밑은 검푸르다
    melanin = tan * (1 + .10 * forehead + .08 * bridge + .10 * cheek + .22 * under + .16 * lids + who["patch"] * (.24 * noise(p * .8, 3, seed + 5) + .26 * noise(p * 4, 3, seed + 6)))
    melanin = melanin + .30 * spots(p, r, round(520 * many), .018, .045, ahead) + .26 * spots(p, r, round(60 * many), .05, .11, ahead) + 1.6 * spots(p, r, 5, .05, .09, ahead)   # 주근깨, 잡티, 점
    color = tone(melanin, np.maximum(blood, .02))
    color = color * (1 - under[:, None] * [.10, .07, .02])
    color = color * (1 - beard[:, None] * [.34, .27, .20])                                                    # 살 속에 비치는 수염 뿌리
    mouth = tone(tan * (1.05 + .25 * noise(p * [9, 9, 2], 2, seed + 7)), flush * (1.2 + .5 * blot)) * [.76, .57, .58]      # 입술은 둘레 살보다 어둡고 조금 붉다
    color = color * (1 - lips[:, None]) + mouth * lips[:, None]

    oil = .28 + .50 * bulb + .42 * bridge + .40 * forehead + .30 * wings + .22 * cheek + .20 * near(chin + [0, 0, .7], 1.3, .9) + .25 * lids + .18 * blot
    pore = .22 + .75 * bulb + .55 * wings + .55 * sum(near(c + [-np.sign(c[0]) * 1.3, 0, .3], 1.7, 1.6) for c in cheeks) + .25 * forehead + .30 * near(chin + [0, 0, .6], 1.5, 1.0) - .5 * (under + lids)
    line = .75 + .25 * (under + lids) - .45 * bulb + .2 * noise(p * 1.2, 2, seed + 8)
    keep = 1 - lips
    oil, pore, line = [np.clip(a * who[k], 0, 1) * keep for a, k in ((oil, "oil"), (pore, "pore"), (line, "line"))]
    return color, np.stack([oil + .35 * lips, pore, line + .35 * lips, zero], -1)


def body(p, seed=0, who=SKINS["tan"]):
    """기준점이 없는 몸의 살. 얼굴보다 핏기와 기름기가 적고 잔금이 도드라진다."""
    r, k, every = np.random.default_rng(seed), who["patch"], np.arange(len(p))
    blood = .8 * who["flush"] * (1 + k * (.35 * noise(p * .10, 3, seed + 1) + .40 * noise(p * .45, 3, seed + 2) + .25 * noise(p * 2.5, 2, seed + 3)))
    melanin = who["tan"] * (1 + k * (.16 * noise(p * .07, 2, seed + 4) + .20 * noise(p * .9, 3, seed + 5)))
    melanin = melanin + .28 * spots(p, r, round(260 * who["freckle"]), .10, .25, every) + 1.2 * spots(p, r, 14, .12, .2, every)
    feel = np.stack([.30 + .12 * noise(p * .3, 2, seed + 6), np.full(len(p), .18), .80 + .15 * noise(p * .3, 2, seed + 7), np.zeros(len(p))], -1)
    return tone(melanin, np.maximum(blood, .02)), np.clip(feel * [who["oil"], who["pore"], who["line"], 0], 0, 1)


def lipfolds(p, marks, lips, seed=0):
    """입술 잔주름. 간격, 깊이, 길이가 저마다 다르고 가운데에서 부챗살처럼 조금 벌어진다. 대부분은 거의 보이지 않는다."""
    r, lm, out = np.random.default_rng(seed + 11), marks, np.zeros(len(p))
    middle = (lm[62][2] + lm[66][2]) / 2
    on = np.where(lips > 0)[0]
    x, h = p[on, 0], p[on, 2] - middle
    sway = .05 * noise(p[on] * [2.2, 1, 3.5], 2, seed + 12)
    for k in range(46):
        up, at = r.random() < .45, r.uniform(-2.5, 2.5)
        a, b = np.sort(r.uniform(.02, .85, 2))                                  # 주름이 시작하고 끝나는 높이
        d = x - at - sway - at * .16 * np.abs(h) - r.normal(0, .10) * h
        t, side = np.abs(h), (h > 0) == up
        out[on] -= r.gamma(1.5, .0042) * np.exp(-(d / r.uniform(.035, .070)) ** 2) * ramp(t, a - .12, a + .08) * ramp(t, b + .15, b - .05) * side
    out[on] += .006 * noise(p[on] * 3.2, 2, seed + 13)                           # 도톰한 굴곡
    return np.maximum(out, -.016)
