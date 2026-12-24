"""천의 표 (ARCHITECTURE.md D-32). 재질표처럼 고르는 바탕이고, 옷 파일에서 항목마다 덮어쓸 수 있다.

weight 무게(kg/m²), stretch 당김(N/m), shear 비틀림(N/m), bend 굽힘(µN·m), friction 살과의 마찰,
crease 세게 꺾인 자리에 자국이 남는 빠르기. look는 빛 엔진의 재질 값이고, 가죽 말고는 woven이다."""
from __future__ import annotations

FABRICS = {
    "denim": {"weight": 0.45, "stretch": 2500, "shear": 160, "bend": 140, "friction": 0.3, "crease": 0.01, "iron": 0.085,
              "look": {"kind": "woven", "color": [0.004, 0.0092, 0.030], "dark": [0.045, 0.052, 0.07], "rough": 0.68, "shine": 0.016, "octaves": 2, "stain_scale": 0.00058, "bump": 0.6, "stain": 0.28, "to": 0.15}},
    "jersey": {"weight": 0.19, "stretch": 420, "shear": 60, "bend": 7, "friction": 0.35, "crease": 0.0, "iron": 0.03,
               "look": {"kind": "woven", "color": [0.62, 0.61, 0.58], "dark": [0.60, 0.59, 0.56], "rough": 0.9, "shine": 0.012, "octaves": 4, "stain_scale": 0.0011, "bump": 0.35, "stain": 0.05, "to": 0.3}},
    "poplin": {"weight": 0.12, "stretch": 1500, "shear": 45, "bend": 8, "friction": 0.3, "crease": 0.004, "iron": 0.03,
               "look": {"kind": "woven", "color": [0.66, 0.67, 0.70], "dark": [0.64, 0.65, 0.68], "rough": 0.7, "shine": 0.02, "octaves": 1, "stain_scale": 0.0004, "bump": 0.3, "stain": 0.04, "to": 0.1}},
    "leather": {"weight": 1.0, "stretch": 1900, "shear": 150, "bend": 35, "friction": 0.45, "crease": 0.006, "iron": 0.02,
                "look": {"color": [0.033, 0.0168, 0.0102], "dark": [0.019, 0.0104, 0.0072], "rough": 0.52, "shine": 0.042, "bump": 0.0002, "stain": 0.55, "stain_scale": 560, "octaves": 3, "from": 0.35, "to": 0.75}},
}
THREADS = {
    "gold": {"color": [0.42, 0.20, 0.055], "rough": 0.65}, "lemon": {"color": [0.52, 0.34, 0.10], "rough": 0.65},
    "cream": {"color": [0.55, 0.52, 0.45], "rough": 0.7}, "white": {"color": [0.66, 0.65, 0.62], "rough": 0.7},
}
TRIMS = {
    "copper": {"color": [0.46, 0.25, 0.15], "rough": 0.46, "metal": 1}, "zinc": {"color": [0.52, 0.52, 0.50], "rough": 0.42, "metal": 1},
    "shell": {"color": [0.50, 0.47, 0.41], "rough": 0.3, "shine": 0.05}, "horn": {"color": [0.075, 0.042, 0.024], "rough": 0.3, "shine": 0.05}, "hole": {"color": [0.02, 0.018, 0.015], "rough": 1},
    "leather": {"color": [0.21, 0.105, 0.045], "rough": 0.5, "stain": 0.6, "stain_scale": 30, "dark": [0.13, 0.06, 0.026]},
    "tab": {"kind": "woven", "color": [0.42, 0.012, 0.02], "dark": [0.40, 0.012, 0.02], "rough": 0.7, "shine": 0.016, "octaves": 1, "stain_scale": 0.0004, "bump": 0.6, "stain": 0.12, "to": 0.15},
    "selvedge": {"kind": "woven", "color": [0.62, 0.60, 0.55], "dark": [0.60, 0.58, 0.53], "rough": 0.7, "shine": 0.016, "octaves": 1, "stain_scale": 0.0005, "bump": 0.6, "stain": 0.12, "to": 0.15},
    "selvedge-line": {"kind": "woven", "color": [0.40, 0.015, 0.02], "dark": [0.36, 0.012, 0.018], "rough": 0.7, "shine": 0.016, "octaves": 1, "stain_scale": 0.0005, "bump": 0.6, "stain": 0.12, "to": 0.15},
}
BACK = {"color": [0.40, 0.40, 0.37], "dark": [0.012, 0.022, 0.055], "stain": 0.2, "rough": 0.85}
"""접어 올린 데님의 안쪽: 흰 씨실이 위로 온다."""


def materials(fabric: dict) -> dict:
    """장면의 재질표에 더할 것."""
    return {"fabric": fabric["look"], "fabric-back": {**fabric["look"], **fabric.get("back", BACK)},
            **{f"thread-{k}": v for k, v in THREADS.items()}, **{f"trim-{k}": v for k, v in TRIMS.items()}}
