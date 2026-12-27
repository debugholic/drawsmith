"""채색과 덧그리기 (ARCHITECTURE.md D-35)."""
from __future__ import annotations

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from drawsmith import cli
from drawsmith.light import paint, touch
from drawsmith.light.engine import CELLS, LightError

SIDE = 120


def ball(size: int = SIDE, radius: float = 0.38, shine: float = 0.0):
    """왼쪽 위에서 빛을 받는 공 하나의 (색, 값, 몫, 튄 빛)."""
    y, x = (np.mgrid[0:size, 0:size] + 0.5) / size - 0.5
    x, y = x / radius, y / radius
    on = (x * x + y * y < 1).astype("f4")
    z = np.sqrt(np.clip(1 - x * x - y * y, 0, 1))
    n = np.stack([x, -z, -y], -1) * on[..., None]
    light = np.clip(n @ np.float32([-0.5, -0.6, 0.62]), 0, 1) * 0.95 + 0.05
    base = np.float32([0.5, 0.1, 0.1]) * on[..., None]
    glare = (np.hypot(x + 0.35, y + 0.35) < 0.18)[..., None] * np.ones(3, "f4") * shine
    cells = np.zeros((size, size, CELLS), "f4")
    cells[..., 3], cells[..., 4:7], cells[..., 7:10], cells[..., 11] = on, base, n, np.where(on > 0, 5 - z, 1e6)
    color = (base * light[..., None] + glare).astype("f4")
    return color, cells, on[..., None], glare.astype("f4")


def style(**part) -> dict:
    return {"format": "drawsmith.style/1", "paint": {"parts": {"ball": part}}}


class Paint(unittest.TestCase):
    def test_light_becomes_steps_and_lines(self):
        color, cells, share, _ = ball()
        img = paint.paint(color, cells, share, ["ball"], style(keep=0)).astype(int)
        self.assertGreater(img[45, 45].sum(), img[75, 80].sum() + 60)             # 빛을 받는 쪽이 밝다
        self.assertTrue((img[2, 2] == 255).all())                                 # 종이
        edge = int(SIDE * (0.5 - 0.38))
        self.assertLess(img[60, edge - 1:edge + 2].sum(-1).min(), img[60, edge + 8].sum())
        np.testing.assert_array_equal(img, paint.paint(color, cells, share, ["ball"], style(keep=0)))

    def test_shade_and_names_come_from_the_style(self):
        color, cells, share, _ = ball()
        blue = [[0, [0, 0, 255]], [1, [0, 0, 255]]]
        named = paint.paint(color, cells, share, ["ball"], style(shade=blue))[60, 60]
        other = paint.paint(color, cells, share, ["cube"], style(shade=blue))[60, 60]
        self.assertEqual(named[0], 0)
        self.assertGreater(other[0], 60)
        p = paint.recipe({"paint": {"parts": {"b*": {"brush": 1}, "ball": {"brush": 2}, "*": {"brush": 3}}}})
        self.assertEqual([paint.way_of(p, n)["brush"] for n in ("ball", "box", "cup")], [2, 1, 3])

    def test_contrast_keeps_the_ends(self):
        v = np.float32([0, 0.3, paint.MIDDLE, 0.8, 1])
        out = paint.harden(v, 2)
        np.testing.assert_allclose(out[[0, 2, 4]], v[[0, 2, 4]], atol=1e-6)
        self.assertLess(out[1], 0.3)
        self.assertGreater(out[3], 0.8)

    def test_rough_skin_spreads_the_glare(self):
        color, cells, share, glare = ball(shine=1.5)
        look = lambda **m: paint.paint(color, cells, share, ["ball"], style(gloss=0.9, **m), glare).astype(int).sum(-1)
        none, sharp, soft = paint.paint(color, cells, share, ["ball"], style(), glare).astype(int).sum(-1), look(), look(gloss_soft=40)
        self.assertGreater((sharp - none).max(), 200)
        self.assertLess((soft - none).max(), (sharp - none).max())                # 약해지고
        self.assertGreater(((soft - none) > 6).sum(), ((sharp - none) > 6).sum())  # 넓어진다

    def test_pattern_survives_the_brush(self):
        color, cells, share, _ = ball()
        spots = np.zeros((SIDE, SIDE), bool)
        spots[50:70:6, 50:70:6] = True
        for a in (color, cells[..., 4:7]):
            a[spots] *= 0.3
        gap = lambda **m: (lambda v: v[46:74, 46:74].mean() - v[spots].mean())(paint.paint(color, cells, share, ["ball"], style(brush=30, **m)).astype(float).mean(-1))
        self.assertGreater(gap(pattern=1), gap() + 3)

    def test_spots_go_and_lines_stay(self):
        v = np.ones((40, 40), "f4")
        v[10:12, 10:12], v[25, 5:35] = 0, 0
        out = paint.unspot(v, 6)
        self.assertEqual(out[10, 10], 1)
        self.assertEqual(out[25, 20], 0)

    def test_thin_strands_do_not_stain_what_is_under(self):
        """성긴 올이 섞인 화소도 밑의 면은 올이 없는 곳과 같은 색으로 칠한다. 점무늬의 선도 서지 않는다."""
        n = 60
        cells = np.zeros((n, n, 13), "f4")
        cells[..., 3], cells[..., 8], cells[..., 11] = 1, -1, 3
        part = np.zeros((n, n), "f4")
        part[10:50:6, 10:50:6] = 0.5
        cells[..., 4:7] = (0.5 * (1 - part) + 0.02 * part)[..., None]
        color, shares = cells[..., 4:7] * 0.8, np.stack([1 - part, part], -1)
        style = lambda thin: {"paint": {"parts": {"b": {"by": "color", "line": 0, "brush": 0, "thin": thin}}}}
        bare = paint.paint(color, cells, shares, ["a", "b"], style(1))[30, 31].astype(int)
        clear = paint.paint(color, cells, shares, ["a", "b"], style(1))
        off = lambda img: np.abs(img.astype(int) - bare).max(-1)[15:45, 15:45].mean()
        self.assertLess(off(clear), 1)

    def test_comb_smooths_along_the_way_only(self):
        """결 따라서는 알갱이가 고르게 되고, 결을 가로지르는 갈래는 남는다."""
        noise = np.random.default_rng(1).random((60, 60)).astype("f4") * 0.4
        x = noise + (np.arange(60) // 6 % 2 * 0.5).astype("f4")                   # 세로로 누운 다발
        way = np.stack([np.full((60, 60), -1, "f4"), np.zeros((60, 60), "f4")], -1)       # 90도의 두 배
        out = paint.comb(x, np.ones((60, 60), "f4"), way, 12)[15:45, 15:45]
        self.assertLess(out.std(0).mean(), 0.45 * x[15:45, 15:45].std(0).mean())
        self.assertGreater(out.mean(0).std(), 0.9 * x[15:45, 15:45].mean(0).std())

    def test_mass_drops_strays_and_fills_gaps(self):
        """뭉치면 튀어나온 낱올은 사라져 종이가 드러나고, 덩어리 속의 빈틈은 메워진다."""
        n = 80
        part = np.zeros((n, n), "f4")
        part[20:60, 20:60] = 1
        part[30:50:7, 30:50:7] = 0
        part[5:20, 40] = 0.5
        cells = np.zeros((n, n, 13), "f4")
        cells[..., 3], cells[..., 8], cells[..., 11] = part, -part, 3 * part
        cells[..., 4:7] = 0.05 * part[..., None]
        look = {"paint": {"parts": {"a": {"by": "color", "line": 0, "brush": 0, "mass": 40}}}}
        img = paint.paint(cells[..., 4:7] * 0.8, cells, part[..., None], ["a"], look)
        self.assertGreater(img[8:14, 40].min(), 240)
        self.assertLess(img[30, 30].max(), 200)

    def test_pen_draws_strands_along_the_way(self):
        """획은 결을 따라 선다. 결과 나란한 쪽보다 가로지르는 쪽에서 밝기가 자주 바뀐다. 키운 종이에 그으면 그림도 커진다."""
        n = 80
        part = np.zeros((n, n), "f4")
        part[15:65, 15:65] = 1
        cells = np.zeros((n, n, 13), "f4")
        cells[..., 3], cells[..., 8], cells[..., 11] = part, -part, 3 * part
        cells[..., 4:7] = 0.2 * part[..., None]
        way = np.stack([-part, 0 * part, part], -1)                               # 세로로 누운 올
        look = {"paint": {"parts": {"a": {"by": "color", "line": 0, "brush": 0, "mass": 20, "pen": {"wide": 20, "ink": 1, "vary": 0}}}}}
        draw = lambda z: paint.paint(cells[..., 4:7] * 0.8, cells, part[..., None], ["a"], look, None, way, z)
        img = draw(1)[25:55, 25:55].astype(float).mean(-1)
        self.assertGreater(np.abs(np.diff(img, axis=1)).mean(), 2 * np.abs(np.diff(img, axis=0)).mean())
        big = draw(2)
        self.assertEqual(big.shape, (160, 160, 3))
        self.assertGreater(big[:16].min(), 240)                                   # 덩어리 밖의 종이에는 획이 없다
        np.testing.assert_array_equal(big, draw(2))

    def test_tip_reaches_down_from_hanging_ends_only(self):
        n = 100
        cover = np.zeros((n, n), "f4")
        cover[20:60, 30:70] = 1
        way = np.stack([-cover, 0 * cover, cover, cover], -1)                     # 세로로 누웠고 모두 끝에 가깝다
        white, ink = np.ones((n, n, 3), "f4"), np.zeros((n, n, 3), "f4")
        p = {**paint.PEN, "tip": 500}
        img = paint.tufts(white, cover, way, ink, ink, p, 40, 1)[..., 0]
        self.assertLess(img[64:, :].min(), 0.2)                                   # 아래로 나간다
        self.assertGreater(img[:18].min(), 0.95)                                  # 위와 옆으로는 나가지 않는다
        self.assertGreater(img[25:50, :24].min(), 0.95)
        way[..., 3] = 0                                                           # 뿌리 쪽이면 긋지 않는다
        np.testing.assert_array_equal(paint.tufts(white, cover, way, ink, ink, p, 40, 1), white)

    def test_outline_goes_on_over_an_edged_part(self):
        color, cells, share, _ = ball()
        plate = share * (np.mgrid[0:SIDE, 0:SIDE][1][..., None] > SIDE * 0.7)                                          # 공의 오른쪽 끝에 붙은 조각
        p = {"format": "drawsmith.style/1", "paint": {"parts": {"plate": {"line": 0, "edge": {"wide": 20, "under": 0, "strength": 0.01}}, "ball": {}}}}
        img = paint.paint(color, cells, np.concatenate([plate, share - plate], -1), ["plate", "ball"], p).astype(int).sum(-1)
        rim = int(SIDE * (0.5 + 0.38))
        self.assertLess(img[60, rim - 2:rim + 2].min(), img[60, rim - 9] * 0.7)

    def test_edge_is_heavy_above_and_light_below(self):
        color, cells, share, _ = ball()
        img = paint.paint(color, cells, share, ["ball"], style(line=0, edge={"wide": 60, "under": 0.2, "ink": [0, 0, 0]}), zoom=2).astype(int).sum(-1)
        top, low = int(2 * SIDE * (0.5 - 0.38)), int(2 * SIDE * (0.5 + 0.38))
        dark = lambda y: (img[y - 8:y + 8, SIDE] < 120).sum()
        self.assertGreater(dark(top), 2)
        self.assertLess(dark(low), dark(top))

    def test_light_through_a_seam_is_not_a_part(self):
        """한 화소에만 옅게 새어 든 뒤의 것은 메우고, 여러 화소에 걸친 것은 둔다."""
        color, cells, share, _ = ball()
        shares = np.concatenate([share, 0 * share], -1).astype("f4")
        shares[60, 60], shares[66:78, 60] = (0.94, 0.06), (0.7, 0.3)
        ways = [paint.way_of(paint.recipe(style()), "ball")] * 2
        _, _, out = paint.sealed(color, cells, shares, ways)
        np.testing.assert_allclose(out[60, 60], [1, 0], atol=1e-6)
        np.testing.assert_allclose(out[71, 60], [0.7, 0.3], atol=1e-6)

    def test_sleek_leaves_what_strands_do_not_cover(self):
        from drawsmith.light import strands

        color = np.random.default_rng(2).random((40, 40, 3)).astype("f4")
        way = np.zeros((40, 40, 3), "f4")
        way[:, 20:] = [-1, 0, 1]
        p = {"comb": 200, "strand": 0, "deep": 1}
        out = strands.sleek(color, way, p)
        np.testing.assert_allclose(out[:, :18], color[:, :18], atol=1e-6)
        self.assertLess(out[10:30, 22:].std(0).mean(), 0.6 * color[10:30, 22:].std(0).mean())
        self.assertIs(strands.sleek(color, way, {**p, "comb": 0}), color)

    def test_without_is_read_and_defaults_to_nothing(self):
        self.assertEqual(paint.recipe({"paint": {"without": ["down"]}})["without"], ["down"])
        self.assertEqual(paint.recipe({"paint": {}})["without"], [])

    def test_same_width_for_any_size(self):
        small, big = (paint.thickness(ball(s)[2][..., 0]) / s for s in (120, 240))
        self.assertAlmostEqual(small, big, delta=0.02)
        self.assertAlmostEqual(big, 0.76, delta=0.04)                             # 둥근 것은 지름

    def test_bad_styles(self):
        for d, where in (({}, "paint"), ({"paint": {"line": {"wide": 1}}}, "paint.line"), ({"paint": {"parts": {"a": {"cuts": [0.5]}}}}, "paint.parts.a"),
                         ({"paint": {"parts": {"*": {"by": "x"}}}}, "paint.parts.*.by")):
            with self.assertRaises(LightError) as e:
                paint.recipe(d)
            self.assertEqual(e.exception.where, where)


class Touch(unittest.TestCase):
    def setUp(self):
        self.img = np.zeros((100, 100, 4), "f4")
        self.img[20:80, 20:80] = [0.8, 0.8, 0.8, 1]

    def do(self, *marks, img=None, size=(100, 100)) -> np.ndarray:
        return touch.touch(self.img if img is None else img, {"size": size, "marks": list(marks)})

    def test_heal_takes_the_color_around(self):
        self.img[50, 25:75, :3] = 0
        out = self.do({"do": "heal", "path": [[24, 50], [76, 50]], "width": 6})
        self.assertGreater(out[50, 30:70, :3].min(), 0.72)

    def test_push_moves_the_edge(self):
        out = self.do({"do": "push", "from": [[80, 22], [80, 50], [80, 78]], "to": [[80, 22], [86, 50], [80, 78]], "reach": 14})
        self.assertGreater(out[50, 83, 3], 0.7)
        self.assertEqual(self.img[50, 83, 3], 0)
        self.assertAlmostEqual(float(out[50, 30, 3]), 1, places=3)

    def test_line_stays_inside_unless_told(self):
        line = {"do": "line", "path": [[5, 50], [95, 50]], "width": 4, "color": [255, 0, 0], "ends": 0}
        self.assertEqual(self.do(line)[50, 10, 3], 0)
        out = self.do({**line, "outside": True})
        self.assertGreater(out[50, 10, 3], 0.9)
        self.assertGreater(out[50, 10, 0], 0.9)

    def test_fill_from_another_place_and_scale(self):
        self.img[20:40, 20:80, :3] = [0, 0, 1]
        mark = {"do": "fill", "shape": [[40, 60], [60, 60], [60, 70], [40, 70]], "source": [[22, 22], [78, 22], [78, 38], [22, 38]]}
        self.assertGreater(self.do(mark)[65, 50, 2] - self.do(mark)[65, 50, 0], 0.8)
        twice = np.repeat(np.repeat(self.img, 2, 0), 2, 1)
        self.assertGreater(self.do(mark, img=twice)[130, 100, 2] - self.do(mark, img=twice)[130, 100, 0], 0.8)

    def test_fill_fades_to_one_side(self):
        mark = {"do": "fill", "shape": [[30, 30], [70, 30], [70, 70], [30, 70]], "color": [0, 0, 0], "fade": [[30, 50], [70, 50]]}
        before, out = self.img[50, :, 0], self.do(mark)[50, :, 0]
        self.assertLess(out[31], 0.05)                                    # 앞의 가장자리는 또렷하다
        self.assertAlmostEqual(float(out[28]), float(before[28]), places=3)
        self.assertAlmostEqual(float(out[69]), float(before[69]), delta=0.03)      # 뒤의 가장자리는 보이지 않는다
        self.assertTrue((np.diff(out[31:69]) >= -1e-4).all())
        with self.assertRaises(LightError):
            self.do({**mark, "fade": [[30, 50], [30, 50]]})

    def test_fill_under_keeps_the_strokes(self):
        self.img[40:60, 50, :3] = 0.4
        mark = {"do": "fill", "shape": [[30, 30], [70, 30], [70, 70], [30, 70]], "color": "under", "ink": [127.5, 255, 255]}
        out = self.do(mark)
        self.assertAlmostEqual(float(out[50, 50, 0]), 0.2, places=2)
        self.assertAlmostEqual(float(out[50, 50, 1]), 0.4, places=2)
        self.assertAlmostEqual(float(out[50, 60, 0]), float(self.img[50, 60, 0]) / 2, places=2)

    def test_curve_passes_through_points(self):
        p = [[0, 0], [10, 2], [12, 20], [40, 22]]
        c = touch.curve(p)
        for q in p:
            self.assertLess(np.linalg.norm(c - q, axis=1).min(), 1e-6)

    def test_errors(self):
        with self.assertRaises(LightError):
            self.do(size=(100, 50))
        with self.assertRaises(LightError) as e:
            self.do({"do": "heal", "path": [[500, 500], [520, 520]], "width": 3})
        self.assertEqual(e.exception.where, "marks[0]")


class Commands(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)

    def put(self, name: str, d) -> str:
        (self.dir / name).write_text(json.dumps(d), encoding="utf-8")
        return str(self.dir / name)

    def run_cli(self, *args) -> tuple[int, dict]:
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = cli.main([*args, "--json"])
        return code, json.loads(out.getvalue())

    def test_scene_to_paint_to_touch(self):
        scene = self.put("s.json", {"format": "drawsmith.scene/1", "size": [80, 60], "rays": 8, "camera": {"at": [0, -6, 1.6], "look": [0, 0, 0.6], "view": 30},
                                    "sky": {"sun": [35, 230]}, "materials": {"red": {"color": [0.6, 0.05, 0.05]}},
                                    "things": [{"use": "ground", "material": "concrete", "area": [-9, 9, -9, 9]}, {"use": "boxes", "material": "red", "items": [[0, 0, 0.6, 1.2, 1.2, 1.2]]}]})
        look, npz, a, b = self.put("y.json", style()), str(self.dir / "v.npz"), str(self.dir / "a.png"), str(self.dir / "b.png")
        code, info = self.run_cli("paint", scene, "--style", look, "-o", a, "--save-cells", npz)
        self.assertEqual((code, sorted(info["parts"])), (0, ["concrete", "red"]))
        z = np.load(npz)
        share = z["shares"][..., z["names"].tolist().index("red")]
        self.assertGreater(share.max(), 250)
        self.assertLess(share[0].max(), 5)
        self.assertEqual(self.run_cli("paint", npz, "--style", look, "-o", b)[0], 0)
        self.assertEqual(Path(a).read_bytes(), Path(b).read_bytes())
        marks = self.put("t.json", {"format": "drawsmith.touch/1", "size": [80, 60], "marks": [{"do": "line", "path": [[10, 30], [70, 30]], "width": 3, "color": [0, 0, 0]}]})
        self.assertEqual(self.run_cli("touch", a, "--with", marks, "-o", b)[0], 0)
        self.assertLess(np.asarray(Image.open(b))[30, 40].max(), 20)

    def test_flow_reads_how_strands_lie(self):
        """화면에서 가로로 누운 올과 세로로 선 올의 방향을 읽는다. 놓을 때 돌리고 옮긴 것도 셈한다."""
        from drawsmith.light.scene import Scene

        scene = Scene(self.put("s.json", {"format": "drawsmith.scene/1", "size": [60, 60], "camera": {"at": [0, -6, 1], "look": [0, 0, 1], "view": 20}, "sky": {"even": 1},
                                          "things": [{"use": "ground", "material": "concrete", "area": [-9, 9, -9, 9]}]}))
        across, upright = [[0, -0.5, z, 0, 0.5, z, 0.03, 0.03] for z in np.arange(0.1, 0.6, 0.05)], [[0, y, 0, 0, y, 1, 0.03, 0.03] for y in np.arange(-0.2, 0.2, 0.05)]
        for ends, want in ((across, 1), (upright, -1)):
            scene.put = lambda t, where: ([{"concrete": np.float32(ends)}], [(0, 0, 0, 0.7, np.pi / 2, 1, 0.5)], [])
            scene.made.clear()
            way = scene.flow(*scene.view(1, [0, 0, 1, 1]))
            self.assertGreater((way[..., 0] * want).max(), 0.95)
            self.assertGreater((way[..., 0] * want).min(), -0.01)
            self.assertLess(np.abs(way[..., 1]).max(), 0.2)
        chain = [[x / 10, 0, 0.5, (x + 1) / 10, 0, 0.5, 0.03, 0.03] for x in range(-5, 5)]                    # 왼쪽이 뿌리인 올 하나
        scene.put = lambda t, where: ([{"concrete": np.float32(chain + chain)}], [(0, 0, 0, 0, 0, 1, 0)], [])
        scene.made.clear()
        way = scene.flow(*scene.view(1, [0, 0, 1, 1]))
        late = np.where(way[..., 2] > 0.9, way[..., 3], np.nan)
        col = np.nanmean(late[:, np.isfinite(late).any(0)], 0)
        self.assertLess(col[:3].mean(), 0.2)
        self.assertGreater(col[-3:].mean(), 0.8)

    def test_errors_say_where(self):
        code, info = self.run_cli("paint", "없음.npz", "--style", self.put("y.json", {"format": "drawsmith.style/1"}), "-o", str(self.dir / "a.png"))
        self.assertEqual((code, info["where"]), (1, "paint"))
        code, info = self.run_cli("touch", "없음.png", "--with", self.put("t.json", {"format": "drawsmith.touch/1", "size": [1, 1], "marks": [{"do": "dance"}]}), "-o", "x.png")
        self.assertEqual((code, info["where"]), (1, "marks[0]"))


if __name__ == "__main__":
    unittest.main()
