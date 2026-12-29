"""재질과 살갗의 빛 성질 (ARCHITECTURE.md D-27). 장면 파일이 이름으로 고르고, 필요한 값만 덮어쓴다."""
from __future__ import annotations

from .building import KINDS

MATERIALS = {
    "clay": {"color": [0.42, 0.41, 0.4], "rough": 0.55},
    "skin": {"kind": "skin", "color": [1, 1, 1], "rough": 0.52, "bump": 1.0, "shine": 0.036, "under": [0.0008, 0.00038, 0.00022]},
    "flesh": {"color": [0.42, 0.2, 0.15], "rough": 0.35},
    "eye": {"color": [1, 1, 1], "rough": 0.9, "shine": 0.004},
    "cornea": {"kind": "glass", "color": [1, 1, 1], "rough": 0.03, "gloss": 0.04, "bump": 0, "shadow": False},
    "hair": {"color": [0.03, 0.017, 0.01], "rough": 0.38},
    "hair_pale": {"color": [0.3, 0.22, 0.15], "rough": 0.36},
    # 머리카락(locks.py). color = 많은 올이 모였을 때의 색. 넷의 짙기를 섞고, 젖으면 짙고 매끈하다
    **{f"{name}{i}": {"kind": "hair", "color": [round(c * k, 5) for c in (0.02, 0.0105, 0.0068)], "rough": rough}
       for name, rough, shades in (("lock", 0.17, (0.5, 0.9, 1.5, 2.4)), ("wet", 0.12, (0.4, 0.6, 0.9, 1.3))) for i, k in enumerate(shades)},
    **{f"tress{i}": {"color": [round(c * k, 5) for c in (0.02, 0.0105, 0.0068)], "rough": 0.42} for i, k in enumerate((0.8, 1.0, 1.25, 1.5))},      # 부피로 빚은 다발
    "scalp": {"color": [0.02, 0.0105, 0.0068], "rough": 0.5},
    # 옷감. nappa = 얇고 부드러운 가죽에 광택 막을 입힌 것, patent = 거울처럼 번들거리는 가죽, stocking = 살이 비치는 스타킹(cover를 올리면 짙어진다)
    "nappa": {"color": [0.013, 0.009, 0.017], "rough": 0.42, "shine": 0.05, "coat": 1, "coat_rough": 0.2, "coat_even": 0.5, "grain": [0.0012, 0.00004]},
    "patent": {"color": [0.01, 0.01, 0.011], "rough": 0.4, "coat": 1, "coat_rough": 0.05, "coat_even": 0.9},
    "stocking": {"kind": "sheer", "color": [0.024, 0.014, 0.021], "rough": 0.5, "shine": 0.045, "cover": 0.68},
    "band": {"color": [0.016, 0.016, 0.018], "rough": 0.75},
    "down": {"color": [0.45, 0.33, 0.22], "rough": 0.4},
    "shorts": {"color": [0.03, 0.034, 0.045], "rough": 0.8},
    "cloth": {"kind": "cloth", "color": [0.62, 0.57, 0.48]},
    "concrete": {"color": [0.27, 0.26, 0.235], "rough": 0.95, "stain": 1, "stain_scale": 0.5, "dark": [0.36, 0.345, 0.31], "from": 0.38, "to": 0.62},
    "asphalt": {"color": [0.085, 0.083, 0.08], "rough": 0.95, "stain": 1, "stain_scale": 0.35, "dark": [0.13, 0.127, 0.12], "from": 0.38, "to": 0.62},
    "grass": {"color": [0.075, 0.095, 0.032], "rough": 0.95, "stain": 1, "stain_scale": 0.09, "dark": [0.19, 0.165, 0.095], "from": 0.38, "to": 0.62},
    "wood": {"color": [0.085, 0.045, 0.028], "rough": 0.7, "stain": 0.8, "stain_scale": 6, "dark": [0.045, 0.025, 0.018]},
    "steel": {"color": [0.36, 0.39, 0.42], "rough": 0.45, "stain": 0.5, "stain_scale": 3, "metal": 0.4, "dark": [0.22, 0.22, 0.21]},
    "white": {"color": [0.72, 0.72, 0.7], "rough": 0.8},
    "glass": {"kind": "glass", "shadow": False, "gloss": 0.05},
    # 나무
    "bark": {"color": [0.11, 0.085, 0.06], "rough": 0.95, "stain": 0.6, "stain_scale": 9, "dark": [0.05, 0.04, 0.03]},
    "leaf": {"kind": "cloth", "color": [0.075, 0.115, 0.032]},
    "hill": {"color": [0.04, 0.06, 0.03], "rough": 0.95, "stain": 1, "stain_scale": 0.01, "dark": [0.08, 0.09, 0.05], "from": 0.38, "to": 0.62},
    # 건물의 창과 붙은 것
    "pvc": {"color": [0.76, 0.755, 0.735], "rough": 0.4, "stain": 0.38, "stain_scale": 2.2, "dark": [0.45, 0.43, 0.38]},
    "gray": {"color": [0.42, 0.39, 0.33], "rough": 0.8, "stain": 0.8, "stain_scale": 7, "dark": [0.16, 0.12, 0.08]},
    "red": {"color": [0.24, 0.035, 0.03], "stain": 0.5, "stain_scale": 4, "dark": [0.12, 0.05, 0.04]},
    "blue": {"color": [0.22, 0.33, 0.38], "stain": 0.5, "stain_scale": 4, "dark": [0.12, 0.12, 0.11]},
    "tar": {"color": [0.045, 0.042, 0.038], "rough": 0.85, "stain": 0.6, "stain_scale": 5, "dark": [0.1, 0.09, 0.075]},
    "rust": {"color": [0.2, 0.085, 0.04], "rough": 0.9, "stain": 1.0, "stain_scale": 4, "dark": [0.075, 0.045, 0.035]},
    "slab": {"color": [0.33, 0.3, 0.23], "rough": 0.9, "stain": 0.9, "stain_scale": 4, "dark": [0.13, 0.11, 0.08]},
    "deck": {"color": [0.12, 0.115, 0.105], "rough": 0.95, "stain": 0.8, "stain_scale": 0.5, "dark": [0.21, 0.2, 0.18]},
    "ac": {"color": [0.62, 0.61, 0.57], "rough": 0.5, "stain": 0.35, "stain_scale": 3, "dark": [0.36, 0.33, 0.27]},
    "grill": {"color": [0.05, 0.05, 0.05]},
    "dish": {"color": [0.66, 0.66, 0.65], "rough": 0.45, "stain": 0.25, "stain_scale": 2, "dark": [0.45, 0.42, 0.37]},
    # 방 안. lit = 저녁에 불이 켜지면 받는 빛
    "dark": {"color": [0.02, 0.02, 0.02], "rough": 0.9},
    "room": {"color": [0.42, 0.4, 0.37], "rough": 0.9, "lit": 0.9},
    "inner": {"color": [0.5, 0.47, 0.42], "rough": 0.9, "stain": 0.4, "stain_scale": 2, "dark": [0.24, 0.21, 0.18], "lit": 0.35},
    "frost": {"color": [0.54, 0.585, 0.59], "rough": 0.4, "lit": 0.45},
    "film": {"color": [0.64, 0.67, 0.67], "rough": 0.35, "lit": 0.5},
    "screen": {"color": [0.17, 0.16, 0.155], "rough": 0.9, "lit": 0.7},
    "blind": {"color": [0.62, 0.62, 0.58], "rough": 0.7, "lit": 0.4},
    "lace": {"kind": "lace", "color": [0.8, 0.8, 0.78]},
    **{f"curtain{i}": {"kind": "cloth", "color": c, "lit": 0.55} for i, c in enumerate(([0.74, 0.73, 0.69], [0.62, 0.57, 0.48], [0.5, 0.37, 0.36], [0.55, 0.6, 0.68]))},
    **{f"goods{i}": {"color": c} for i, c in enumerate((
        [0.33, 0.2, 0.12], [0.17, 0.22, 0.18], [0.27, 0.17, 0.22], [0.5, 0.48, 0.43], [0.22, 0.27, 0.34], [0.42, 0.37, 0.2], [0.05, 0.05, 0.06]))},
    # 겉면 그림(facade.py)이 붙는 곳. vary = 같은 건물이라도 채마다 색이 다른 정도
    **{f"{kind}-{part}": {"rough": rough, "bump": bump, "vary": 1} for kind in KINDS for part, rough, bump in (("wall", 0.55, 0.006), ("conc", 0.85, 0.012), ("plas", 0.9, 0.02))},
    # 길
    "pole": {"color": [0.25, 0.25, 0.25]},
    "lamp": {"color": [0.5, 0.5, 0.48], "rough": 0.5},
    **{f"car{i}": {"color": c, "rough": 0.28} for i, c in enumerate((
        [0.55, 0.55, 0.56], [0.03, 0.03, 0.035], [0.33, 0.02, 0.02], [0.05, 0.1, 0.22], [0.72, 0.72, 0.7], [0.2, 0.21, 0.22], [0.28, 0.25, 0.18]))},
    "car_glass": {"color": [0.02, 0.025, 0.03], "rough": 0.12},
    "car_tail": {"color": [0.3, 0.015, 0.01], "rough": 0.3},
    "car_head": {"color": [0.75, 0.75, 0.72], "rough": 0.2},
    "tire": {"color": [0.025, 0.025, 0.025], "rough": 0.8},
}
"""재질. 색은 선형 빛의 반사율(0~1), stain은 얼룩. 항목의 뜻은 scene.py의 PLAIN에 있다."""

SKINS = {
    "tan": {"tan": 0.56, "flush": 0.27, "oil": 1.0, "pore": 1.0, "line": 1.0, "patch": 1.0, "freckle": 1.0, "crease": 1.0, "smile": 1.0},   # 볕에 그은 살(기준)
    "fair": {"tan": 0.17, "flush": 0.31, "oil": 0.85, "pore": 0.8, "line": 0.9, "patch": 1.1, "freckle": 1.5, "crease": 0.8, "smile": 1.0},   # 흰 살. 핏기와 주근깨가 비친다
    "dark": {"tan": 1.7, "flush": 0.3, "oil": 1.25, "pore": 0.9, "line": 0.9, "patch": 0.7, "freckle": 0.4, "crease": 0.9, "smile": 1.0},   # 짙은 살. 핏기는 덜 보이고 기름기가 더 보인다
    "young": {"tan": 0.36, "flush": 0.27, "oil": 0.9, "pore": 0.45, "line": 0.6, "patch": 0.6, "freckle": 0.4, "crease": 0.3, "smile": 1.0},   # 스무 살 안팎. 모공과 주름이 옅고 고르다
    "old": {"tan": 0.62, "flush": 0.33, "oil": 0.45, "pore": 1.15, "line": 1.4, "patch": 1.5, "freckle": 2.4, "crease": 2.3, "smile": 1.5},   # 예순 넘은 살. 마르고 얼룩과 잔금이 많다
}
"""살갗. tan 갈색 색소, flush 핏기, oil 기름기, pore 모공, line 잔금, patch 얼룩, freckle 주근깨, crease 주름, smile 입가 주름의 깊이."""
