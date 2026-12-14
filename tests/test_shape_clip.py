"""2D 도형, 폴리곤 클리핑, 합집합 검사 (t32, ARCHITECTURE.md D-01, D-08)."""
from __future__ import annotations

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from drawsmith import cli
from drawsmith.drawing import document, edit
from drawsmith.geometry import clip, shape2d
from drawsmith.geometry.shape2d import GeometryError


def area(p):
    p = np.asarray(p, float)
    return 0.5 * abs(np.dot(p[:, 0], np.roll(p[:, 1], -1)) - np.dot(p[:, 1], np.roll(p[:, 0], -1)))


def shape(**over):
    s = {"id": "arm", "axis": [[100, 100], [100, 300]], "widths": [[0, 20]], "caps": "flat"}
    s.update(over)
    return s


SQUARE = np.array([[0, 0], [10, 0], [10, 10], [0, 10]], float)


class ShapeTest(unittest.TestCase):
    def test_straight_flat_is_rectangle(self):
        o = shape2d.outline(shape())
        self.assertAlmostEqual(area(o.points), 40 * 200, places=3)
        self.assertEqual(o.points[:, 0].min(), 80)
        self.assertEqual(o.points[:, 0].max(), 120)
        self.assertEqual(o.warnings, [])

    def test_sides_follow_axis_direction(self):
        # 아래로 가는 축(y 증가)의 진행 방향 왼쪽은 화면 +x 쪽이다.
        o = shape2d.outline(shape(widths=[[0, 30, 10]]))
        self.assertEqual(o.points[:, 0].max(), 130)
        self.assertEqual(o.points[:, 0].min(), 90)

    def test_round_cap_adds_half_disc(self):
        flat = area(shape2d.outline(shape()).points)
        rnd = area(shape2d.outline(shape(caps="round")).points)
        self.assertAlmostEqual(rnd - flat, np.pi * 20 ** 2, delta=np.pi * 400 * 0.02)
        self.assertAlmostEqual(shape2d.outline(shape(caps="round")).points[:, 1].min(), 80, places=3)

    def test_numeric_cap_is_bulge_length(self):
        o = shape2d.outline(shape(caps=["flat", 5]))
        self.assertAlmostEqual(o.points[:, 1].max(), 305, places=3)
        self.assertEqual(o.points[:, 1].min(), 100)

    def test_width_table_interpolates_without_overshoot(self):
        rows = [[0, 10], [0.3, 30], [0.6, 30], [1, 5]]
        t = np.linspace(0, 1, 501)
        a, b = shape2d.widths_at(rows, t)
        self.assertTrue(np.all(a <= 30 + 1e-9) and np.all(a >= 5 - 1e-9))
        np.testing.assert_allclose(a[[0, 150, 300, 500]], [10, 30, 30, 5], atol=1e-9)
        np.testing.assert_array_equal(a, b)

    def test_curved_axis_passes_points(self):
        o = shape2d.outline(shape(axis=[[100, 100], [160, 200], [100, 300]], widths=[[0, 10]]))
        self.assertTrue(clip.contains(o.points, np.array([[160, 200]]))[0])
        self.assertFalse(clip.contains(o.points, np.array([[100, 200]]))[0])

    def test_fold_warning(self):
        o = shape2d.outline(shape(axis=[[100, 100], [140, 140], [100, 180]], widths=[[0, 60]]))
        self.assertTrue(any("접힙니다" in w for w in o.warnings))

    def test_deterministic_and_quantized(self):
        s = shape(axis=[[10.3, 20.7], [80.1, 140.9], [33.3, 260.2]], widths=[[0, 12, 9], [1, 4]], caps="round")
        a, b = shape2d.outline(s).points, shape2d.outline(s).points
        np.testing.assert_array_equal(a, b)
        np.testing.assert_array_equal(a * 1024, np.round(a * 1024))

    def test_file_errors_point_to_path(self):
        def where(obj):
            with self.assertRaises(GeometryError) as cm:
                shape2d.parse_shape_file(obj)
            return cm.exception.where
        f = {"format": shape2d.FORMAT, "shapes": [shape()]}
        self.assertEqual(where({**f, "format": "x"}), "format")
        self.assertEqual(where({**f, "shapes": [shape(widths=[[0, 1], [0, 2]])]}), "shapes[0].widths[1][0]")
        self.assertEqual(where({**f, "shapes": [shape(widths=[[0, -1]])]}), "shapes[0].widths[0][1]")
        self.assertEqual(where({**f, "shapes": [shape(axis=[[1, 1], [1, 1]])]}), "shapes[0].axis[1]")
        self.assertEqual(where({**f, "shapes": [shape(caps="pointy")]}), "shapes[0].caps")
        self.assertEqual(where({**f, "shapes": [shape(), shape()]}), "shapes[1].id")
        self.assertEqual(where({**f, "shapes": [shape(color=1)]}), "shapes[0].color")


class ClipTest(unittest.TestCase):
    def test_inside_outside_split(self):
        line = [[-5, 5], [15, 5]]
        self.assertEqual(clip.clip_polyline(line, [SQUARE], inside=True), [(0.25, 0.75)])
        self.assertEqual(clip.clip_polyline(line, [SQUARE], inside=False), [(0.0, 0.25), (0.75, 1.0)])

    def test_multiple_polygons_act_as_union(self):
        line = [[-5, 5], [25, 5]]
        two = [SQUARE, SQUARE + [8, 0]]
        self.assertEqual(clip.clip_polyline(line, two, inside=False), [(0.0, 5 / 30), (23 / 30, 1.0)])

    def test_stroke_pieces_keep_keys_and_interpolate(self):
        st = {"id": "line/arm/0", "layer": "line", "points": [[-5, 5], [5, 5], [15, 5]],
              "width": [1, 3, 5], "alpha": 0.8, "brush": {"kind": "pencil"}}
        out = clip.clip_stroke(st, [SQUARE], inside=False)
        self.assertEqual([p["id"] for p, _ in out], ["line/arm/0:0", "line/arm/0:1"])
        self.assertEqual(out[0][0]["points"], [[-5.0, 5.0], [0.0, 5.0]])
        self.assertEqual(out[0][0]["width"], [1.0, 2.0])
        self.assertEqual(out[1][0]["width"], [4.0, 5.0])
        self.assertEqual(out[1][0]["alpha"], 0.8)
        self.assertEqual(out[1][0]["brush"], {"kind": "pencil"})
        self.assertEqual([r for _, r in out], [[0.0, 0.25], [0.75, 1.0]])

    def test_pieces_go_into_drawing(self):
        doc = document.new_drawing(100, 100, layers=[("line", True)])
        st = {"id": "s", "layer": "line", "points": [[-5, 5], [5, 5], [15, 5]], "width": [1, 3, 5]}
        edit.add_strokes(doc, [p for p, _ in clip.clip_stroke(st, [SQUARE], inside=False)])
        document.validate(doc)

    def test_fully_inside_or_outside(self):
        st = {"id": "s", "points": [[2, 2], [8, 8]], "width": 1}
        self.assertEqual(len(clip.clip_stroke(st, [SQUARE], inside=True)), 1)
        self.assertEqual(clip.clip_stroke(st, [SQUARE], inside=False), [])

    def test_union_area_and_hole(self):
        u = clip.union([SQUARE, SQUARE + 5])
        self.assertEqual(len(u), 1)
        self.assertAlmostEqual(area(u[0]), 175.0)
        # 네 막대로 만든 고리: 바깥 고리 + 구멍 고리
        bars = [np.array(b, float) for b in (
            [[0, 0], [30, 0], [30, 5], [0, 5]], [[0, 25], [30, 25], [30, 30], [0, 30]],
            [[0, 0], [5, 0], [5, 30], [0, 30]], [[25, 0], [30, 0], [30, 30], [25, 30]])]
        rings = clip.union(bars)
        self.assertEqual(sorted(round(area(r)) for r in rings), [400, 900])

    def test_union_disjoint_keeps_both(self):
        self.assertEqual(len(clip.union([SQUARE, SQUARE + 50])), 2)


class CliTest(unittest.TestCase):
    def run_cli(self, *argv, stdin=None):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = cli.main(list(argv))
        return code, out.getvalue(), err.getvalue()

    def test_shape_then_clip(self):
        with tempfile.TemporaryDirectory() as d:
            sp, pp, lp = Path(d, "s.json"), Path(d, "p.json"), Path(d, "l.json")
            sp.write_text(json.dumps({"format": shape2d.FORMAT, "shapes": [shape()]}))
            code, out, _ = self.run_cli("shape", str(sp), "--json")
            self.assertEqual(code, 0)
            res = json.loads(out)
            self.assertEqual((res["ok"], res["format"], res["polygons"][0]["id"]), (True, clip.POLYGONS_FORMAT, "arm"))
            pp.write_text(out)
            lp.write_text(json.dumps({"id": "x", "layer": "line", "points": [[0, 200], [200, 200]], "width": 2}))
            for target in (pp, sp):                       # 폴리곤 파일, 도형 파일 둘 다
                code, out, _ = self.run_cli("clip", str(lp), "--outside", str(target), "--json")
                res = json.loads(out)
                self.assertEqual(code, 0)
                self.assertEqual([s["points"] for s in res["strokes"]],
                                 [[[0.0, 200.0], [80.0, 200.0]], [[120.0, 200.0], [200.0, 200.0]]])
                self.assertEqual(res["pieces"][1], {"id": "x:1", "from": "x", "range": [0.6, 1.0]})

    def test_errors_exit_1_with_where(self):
        with tempfile.TemporaryDirectory() as d:
            sp = Path(d, "s.json")
            sp.write_text(json.dumps({"format": shape2d.FORMAT, "shapes": [shape(widths=[[2, 1]])]}))
            code, out, _ = self.run_cli("shape", str(sp), "--json")
            self.assertEqual(code, 1)
            self.assertEqual(json.loads(out)["where"], "shapes[0].widths[0][0]")
            code, out, _ = self.run_cli("clip", str(Path(d, "none.json")), "--inside", str(sp), "--json")
            self.assertEqual(code, 1)
            self.assertIn("선 파일이 없습니다", json.loads(out)["error"])


if __name__ == "__main__":
    unittest.main()
