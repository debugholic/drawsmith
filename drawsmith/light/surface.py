"""재질과 살갗의 빛 성질 (ARCHITECTURE.md D-27). 장면 파일이 이름으로 고르고, 필요한 값만 덮어쓴다."""
from __future__ import annotations

MATERIALS = {
    "clay": {"color": [0.42, 0.41, 0.4], "rough": 0.55},
    "skin": {"kind": "skin", "color": [1, 1, 1], "rough": 0.52, "bump": 1.0, "shine": 0.036, "under": [0.0008, 0.00038, 0.00022]},
    "flesh": {"color": [0.42, 0.2, 0.15], "rough": 0.35},
    "eye": {"color": [1, 1, 1], "rough": 0.9, "shine": 0.004},
    "cornea": {"kind": "glass", "color": [1, 1, 1], "rough": 0.03, "gloss": 0.04, "bump": 0, "shadow": False},
    "hair": {"color": [0.03, 0.017, 0.01], "rough": 0.38},
    "hair_pale": {"color": [0.3, 0.22, 0.15], "rough": 0.36},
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
