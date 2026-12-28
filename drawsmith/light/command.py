"""`light`, `skins`(ARCHITECTURE.md D-27), `paint`, `touch`(D-35) 명령. cli.py는 여기로 넘기기만 한다."""
from __future__ import annotations

import json
import sys
import time


def part_of(text: str) -> list[float]:
    v = [float(x) for x in text.split(",")]
    if len(v) != 4 or not (0 <= v[0] < v[2] <= 1 and 0 <= v[1] < v[3] <= 1):
        raise ValueError(text)
    return v


def add_parsers(sub) -> None:
    for name, text in (("light", "장면 파일 → 빛을 계산한 그림 (D-27)"), ("skins", "살갗만 바꾼 그림을 한 줄로 늘어놓기 (D-27)")):
        s = sub.add_parser(name, help=text)
        s.add_argument("scene", metavar="장면파일")
        s.add_argument("-o", "--out", required=True, metavar="그림파일", help=".png 또는 .jpg")
        s.add_argument("--when", metavar="때", help="장면 파일의 times에 적은 때")
        s.add_argument("--rays", type=int, metavar="N", help="화소마다 쏘는 빛의 수. 적으면 빠르고 거칠다")
        s.add_argument("--scale", type=float, default=1.0, metavar="배", help="그림 크기의 배수. 살필 때는 0.5")
        s.add_argument("--part", type=part_of, default=[0, 0, 1, 1], metavar="x0,y0,x1,y1", help="그림에서 뽑을 자리 (0~1)")
        s.add_argument("--as", dest="style", choices=("photo", "drawing", "tone", "shape"), default="photo", help="사진, 그림, 명암만, 모양만")
        if name == "light":
            s.add_argument("--save-cells", metavar="NPZ", help="뽑은 값을 남긴다")
            s.add_argument("--cells", metavar="NPZ", help="남겨 둔 값으로 마무리만 다시 한다")
        else:
            s.add_argument("--try", dest="tries", type=lambda v: v.split(","), metavar="이름,…", help="견줄 살갗. 기본은 모두")
        s.add_argument("--json", action="store_true")
    s = sub.add_parser("paint", help="장면이나 뽑아 둔 값 → 화풍 파일대로 칠한 그림 (D-35)")
    s.add_argument("source", metavar="장면파일|NPZ", help="장면 파일, 또는 --save-cells로 남긴 값")
    s.add_argument("--style", required=True, metavar="화풍파일", help="색과 굵기를 적은 drawsmith.style/1의 paint")
    s.add_argument("-o", "--out", required=True, metavar="그림파일", help=".png 또는 .jpg")
    s.add_argument("--when", metavar="때", help="장면 파일의 times에 적은 때")
    s.add_argument("--rays", type=int, metavar="N", help="화소마다 쏘는 빛의 수")
    s.add_argument("--scale", type=float, default=1.0, metavar="배", help="그림 크기의 배수")
    s.add_argument("--part", type=part_of, default=[0, 0, 1, 1], metavar="x0,y0,x1,y1", help="그림에서 뽑을 자리 (0~1)")
    s.add_argument("--save-cells", metavar="NPZ", help="뽑은 값을 남긴다. 칠하기만 다시 할 때 쓴다")
    s.add_argument("--like", metavar="NPZ", help="planes 화풍에서, 온 그림의 --save-cells와 같은 밝기로 부분(--part)을 칠한다 (D-47)")
    s.add_argument("--zoom", type=int, default=1, choices=(1, 2, 3), metavar="배", help="칠을 이만큼 키운 종이에 가는 붓(pen)의 획을 긋는다. 그림도 그만큼 커진다")
    s.add_argument("--json", action="store_true")
    s = sub.add_parser("touch", help="칠한 그림 위에 덧그리기 (D-35)")
    s.add_argument("picture", nargs="?", metavar="그림파일", help="없으면 손질 파일의 paper 색으로 빈 종이에서 시작한다 (D-43)")
    s.add_argument("--with", dest="marks", required=True, metavar="손질파일", help="고칠 것을 차례대로 적은 drawsmith.touch/1")
    s.add_argument("--cells", metavar="NPZ", help="paint --save-cells로 남긴 값. part와 light를 쓸 때 준다")
    s.add_argument("--scale", type=float, default=1.0, metavar="배", help="빈 종이에서 시작할 때 크기의 배수")
    s.add_argument("-o", "--out", required=True, metavar="그림파일")
    s.add_argument("--json", action="store_true")


def shoot(scene, rays, scale, part, style):
    """(점을 지운 색, 화소마다의 값). 그림은 drawing의 fine배로 촘촘히 뽑고, 화소마다 쏘는 수를 그만큼 나눈다."""
    fine = scene.drawing["fine"] if style == "drawing" else 1
    w, h, cam = scene.view(scale * fine, part)
    c, d = scene.d["camera"], scene.d
    light = scene.load()
    cells = light.render(cam, w, h, max(round((rays or d.get("rays", 32)) / fine ** 2), 1), d.get("bounces", 5), c.get("lens", 0), c.get("focus", 1), 0 if "mesh" in c else scene.photo["far"])
    return light.calm(cells, scene.calm), cells


def _light(args) -> dict:
    import numpy as np

    from . import finish, image, strands
    from .engine import LightError
    from .scene import Scene

    scene = Scene(args.scene, args.when)
    if args.cells:
        try:
            z = np.load(args.cells)
            color, cells, part = z["color"], z["cells"], z["part"].tolist()
            way = z["way"] if "way" in z.files else None
        except (OSError, KeyError, ValueError):
            raise LightError("--save-cells로 남긴 파일이 아닙니다.", args.cells) from None
    else:
        part = args.part
        color, cells = shoot(scene, args.rays, args.scale, part, args.style)
        way = scene.flow(*scene.view(args.scale, part)) if args.style == "photo" and scene.photo["comb"] else None
    if args.save_cells:
        np.savez(args.save_cells, color=color, cells=cells, part=part, **({} if way is None else {"way": way}))
    if args.style == "photo" and way is not None:
        color = strands.sleek(color, way, scene.photo)
    img, more = finish.finish(scene, args.style, color, cells, part)
    image.save(args.out, img)
    return {"size": [img.shape[1], img.shape[0]], **more, "warnings": scene.warnings()}


def _paint(args) -> dict:
    import numpy as np

    from drawsmith.io import style

    from . import image, paint
    from .engine import LightError
    from .scene import Scene

    try:
        look = style.load(args.style)
    except style.StyleError as exc:
        raise LightError(exc.message, exc.where or args.style) from None
    if "planes" in (look.get("paint") or {}):
        return _planes(args, look)
    recipe = paint.recipe(look)
    without = recipe["without"]                                                                  # 빛을 뽑기 전에 화풍 파일의 잘못부터 알린다
    if args.source.lower().endswith(".npz"):
        try:
            z = np.load(args.source)
            color, cells, shares, names = z["color"], z["cells"], z["shares"] / np.float32(255), z["names"].tolist()
        except (OSError, KeyError, ValueError):
            raise LightError("paint --save-cells로 남긴 파일이 아닙니다.", args.source) from None
        shine, way, warnings = *(z[k] if k in z.files else None for k in ("shine", "way")), []
    else:
        scene = Scene(args.source, args.when)
        scene.without = without
        color, cells = shoot(scene, args.rays, args.scale, args.part, "paint")
        shares, names = scene.shares(*scene.view(args.scale, args.part))
        way = scene.flow(*scene.view(args.scale, args.part)) if any(v["comb"] or v["pen"] for v in (paint.way_of(recipe, n) for n in names)) else None
        shares = np.uint8(shares * 255 + 0.5) / np.float32(255)                         # 남긴 값으로 다시 칠해도 같은 그림이 나오게
        shine, warnings = None, scene.warnings()
    if args.save_cells:
        np.savez(args.save_cells, color=color, cells=cells, shares=np.uint8(shares * 255 + 0.5), names=names, **({} if way is None else {"way": way}))
    img = paint.paint(color, cells, shares, names, look, shine, way, args.zoom)
    image.save(args.out, img)
    return {"size": [img.shape[1], img.shape[0]], "parts": names, "warnings": warnings}


def _planes(args, look: dict) -> dict:
    """면을 나누고 붓을 겹치는 채색 (D-47)."""
    from pathlib import Path

    import numpy as np

    from . import facet, features, image
    from .engine import LightError
    from .scene import Scene

    p, full = facet.recipe(look), None
    if args.zoom != 1:
        raise LightError("planes 화풍에서는 --zoom 대신 --scale을 씁니다.", "--zoom")
    if args.like:                                                       # 부분만 따로 칠할 때 온 그림과 같은 밝기로 맞춘다
        whole, kept = facet.load(args.like)
        full = dict(zip(whole["lights"], kept["full"].tolist()))
    if args.source.lower().endswith(".npz"):
        cells, more = facet.load(args.source)
        part = more["part"].tolist()
    else:
        scene, part = Scene(args.source, args.when), args.part
        scene.without = p["without"]
        cells = facet.measure(scene, list(p["lights"]), args.rays or scene.d.get("rays", 16), args.scale, part, p["half"])
        more = features.spots(scene, part) or {}
    img, used = facet.paint(cells, look, Path(args.style).parent, part, full)
    if args.save_cells:
        facet.save(args.save_cells, cells, {**more, "part": np.array(part, float), "full": np.array([used[k] for k in cells["lights"]])})
    image.save(args.out, img)
    return {"size": [img.shape[1], img.shape[0]], "parts": cells["names"], "warnings": []}


def _touch(args) -> dict:
    from . import touch

    return touch.run(args.picture, args.marks, args.out, args.cells, args.scale)


def _skins(args) -> dict:
    import numpy as np

    from . import finish, image, skin, surface
    from .engine import LightError
    from .scene import Scene

    names, warnings = args.tries or list(surface.SKINS), []
    for name in names:
        skin.who(name)
    row, gain = [], None
    for name in names:
        scene = Scene(args.scene, args.when)
        worn = [t for t in scene.d["things"] if "skin" in t]
        if not worn:
            raise LightError("살갗을 입힌 것이 장면에 없습니다.", "things")
        for t in worn:
            t["skin"] = name
        if scene.photo["gain"] is None:              # 밝기가 같아야 살색을 견줄 수 있다. 첫 그림의 밝기를 끝까지 쓴다
            scene.photo["gain"] = gain
        img, more = finish.finish(scene, args.style, *shoot(scene, args.rays, args.scale, args.part, args.style), args.part)
        gain, warnings = more.get("gain"), scene.warnings()
        row += [np.full((len(img), 8, 3), 255, "u1"), img]
    img = np.hstack(row[1:])
    image.save(args.out, img)
    return {"size": [img.shape[1], img.shape[0]], "skins": names, "warnings": warnings}


def run(args) -> int:
    """성공하면 0, 장면 파일이나 실행 환경의 잘못이면 1."""
    from .engine import LightError

    t0 = time.perf_counter()
    try:
        info = {"light": _light, "skins": _skins, "paint": _paint, "touch": _touch}[args.command](args)
    except (LightError, OSError, ValueError, TypeError, KeyError, IndexError) as exc:
        message, where = getattr(exc, "message", f"값이 형식에 맞지 않습니다 ({type(exc).__name__}: {exc})"), getattr(exc, "where", "")
        if args.json:
            print(json.dumps({"ok": False, "command": args.command, "error": message, "where": where}, ensure_ascii=False))
        else:
            print(f"drawsmith {args.command}: {where + ': ' if where else ''}{message}", file=sys.stderr)
        return 1
    dt = round(time.perf_counter() - t0, 2)
    if args.json:
        print(json.dumps({"ok": True, "command": args.command, "out": args.out, **info, "seconds": dt}, ensure_ascii=False))
    else:
        for w in info["warnings"]:
            print("주의:", w, file=sys.stderr)
        more = f", 왼쪽부터 {', '.join(info['skins'])}" if "skins" in info else f", 밝기 {info['gain']}" if "gain" in info else ""
        print(f"{args.command}: {info['size'][0]}x{info['size'][1]}{more} → {args.out} ({dt}초)")
    return 0
