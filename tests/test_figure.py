"""인물 계산 명령: skeleton --fit, mass, curve, sheet, 측정식 bend·reversals·join (ARCHITECTURE.md D-17)."""
from __future__ import annotations

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from drawsmith import cli
from drawsmith.check import expr
from drawsmith.drawing import document
from drawsmith.figure import curve as cv
from drawsmith.figure.outline import union_outline
from drawsmith.io import batch

FIX = Path(__file__).parent / "fixtures"


def run(*argv):
    out = io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
        code = cli.main([str(a) for a in argv])
    return code, out.getvalue()


def circle(cx, cy, r, n=120):
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return np.stack([cx + r * np.cos(t), cy + r * np.sin(t)], 1)


def write(path, obj):
    path.write_text(json.dumps(obj), encoding="utf-8")
    return path


class OutlineTest(unittest.TestCase):
    def test_two_squares_union(self):
        a = np.array([[0, 0], [100, 0], [100, 100], [0, 100]], float)
        o = union_outline([a, a + [50, 0]])
        self.assertAlmostEqual(o[:, 0].min(), 0, delta=2)
        self.assertAlmostEqual(o[:, 0].max(), 150, delta=2)
        self.assertAlmostEqual(o[:, 1].max(), 100, delta=2)


class CurveMathTest(unittest.TestCase):
    def test_circle_has_no_corner(self):
        C = cv.resample(np.vstack([circle(0, 0, 100), circle(0, 0, 100)[:1]]), 3)
        m = cv.bend(C, 165, 3)
        self.assertLess(m["corner_deg"], 3)
        self.assertEqual(cv.reversals(C), 0)

    def test_square_corner(self):
        sq = cv.resample(np.array([[0, 0], [100, 0], [100, 100]], float), 3)
        self.assertGreater(cv.bend(sq, 165, 3)["corner_deg"], 60)

    def test_bridge_ends_on_line(self):
        S = cv.resample(np.array([[0, 0], [200, 0], [200, 200], [0, 200], [0, 0]], float), 3)
        B = cv.bridge(S, [200, 0], 30, 0.0)
        for end in (B[0], B[-1]):
            self.assertLess(cv.dist_to_poly(end, S), 1.0)
        self.assertLess(cv.bend(B, 165, 3)["corner_deg"], cv.bend(S, 165, 3)["corner_deg"])


class CommandTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())

    def body(self):
        b = {"skeleton": json.loads((FIX / "stick.skeleton.json").read_text()),
             "sections": {"limb": [[0, 0.1, 0.1, 0.1, 0.1], [1, 0.06, 0.06, 0.06, 0.06]]},
             "landmarks": {"top": 6.0}}
        return write(self.tmp / "body.json", b)

    def test_skeleton_fit(self):
        code, _ = run("skeleton", FIX / "stick.skeleton.json", FIX / "stick.pose.json", "--scale", 100,
                      "--fit", 400, 500, "-o", self.tmp / "sk.json")
        self.assertEqual(code, 0)
        sk = json.loads((self.tmp / "sk.json").read_text())
        W, H = sk["camera"]["size"]
        self.assertTrue(W >= 400 and H >= 500)
        px = np.array([j["pixel"] for j in sk["joints"]])
        self.assertTrue((px[:, 0] > 0).all() and (px[:, 0] < W).all())
        self.assertTrue((px[:, 1] > 0).all() and (px[:, 1] < H).all())

    def test_mass_and_curve_and_sheet(self):
        spec = write(self.tmp / "m.json", {
            "format": "drawsmith.masses/1",
            "frames": [{"name": "t", "x": [1, 0, 0], "up": {"sub": ["top", "root"]}}],
            "masses": [
                {"name": "trunk", "axis": ["root", "top"], "front": "t.front", "out": "t.x", "section": "limb"},
                {"name": "leg", "axis": ["leg.{side}.a", "leg.{side}.c"], "front": [0, 0, 1], "out": [1, 0, 0],
                 "section": "limb", "bulges": [["front", 0.2, 0.8, 0.5, 0.05]]},
                {"name": "head", "ellipsoid": {"center": "top", "radii": [0.2, 0.25, 0.2], "frame": "t"}}],
            "groups": {"body": ["trunk", "leg", "head"]},
            "balance": {"segments": [{"at": "spine", "mass": 2}, {"at": "leg.{side}.b", "mass": 1}],
                        "support": ["leg.{side}.c", "root"]}})
        polys = self.tmp / "polys.json"
        code, out = run("mass", self.body(), FIX / "stick.pose.json", spec, "--scale", 100,
                        "--fit", 400, 700, "-o", polys, "--json")
        self.assertEqual(code, 0, out)
        bal = json.loads(out)["balance"]
        self.assertEqual(set(bal), {"position", "pixel", "support_x", "inside", "offset_px"})
        ids = [p["id"] for p in json.loads(polys.read_text())["polygons"]]
        self.assertEqual(ids, ["trunk", "leg", "head", "body"])

        run("skeleton", FIX / "stick.skeleton.json", FIX / "stick.pose.json", "--scale", 100,
            "--fit", 400, 700, "-o", self.tmp / "sk.json")
        curves = write(self.tmp / "c.json", {
            "format": "drawsmith.curves/1", "scale": 100, "lines": {"body": "polys.json#body"},
            "joints": "sk.json",
            "curves": [
                {"id": "explore/a/T", "bridge": {"on": "body", "near": "j:top", "half": 20, "bulge": 0}},
                {"id": "explore/a/F", "bridge": {"on": "body", "near": "j:top", "half": 20, "bulge": 0.1}},
                {"id": "line/back", "chain": [{"on": "body", "near": "j:root"}, "j:spine",
                                              {"on": "body", "near": "j:top"}], "fair": 2, "label": ["body"]},
                {"id": "fixed", "splice": {"on": "body", "with": ["explore/a/F"]}, "emit": False},
                {"id": "line/body", "line": "fixed", "light": {"from": [-0.6, -0.8]}}]})
        strokes = self.tmp / "s.json"
        code, out = run("curve", curves, "-o", strokes, "--polygons", self.tmp / "p2.json", "--json")
        self.assertEqual(code, 0, out)
        rep = {r["id"]: r for r in json.loads(out)["report"]}
        self.assertIn("join_deg", rep["explore/a/T"])
        self.assertIn("fair_shift", rep["line/back"])
        self.assertIn("runs", rep["line/back"])
        made = [p["id"] for p in json.loads((self.tmp / "p2.json").read_text())["polygons"]]
        self.assertEqual(made, ["fixed", "line/body"])
        S = json.loads(strokes.read_text())
        self.assertEqual([s["id"] for s in S], ["explore/a/T", "explore/a/F", "line/back", "line/body"])
        self.assertIsInstance(S[-1]["width"], list)

        d = self.tmp / "d.json"
        code, out = run("new", d, "--size", 400, 700, "--layer", "explore", "--layer", "line", "--force")
        self.assertEqual(code, 0, out)
        code, out = run("curve", curves, "--add", d)
        self.assertEqual(code, 0, out)
        code, out = run("curve", curves, "--add", d)   # 같은 ID는 바꾼다
        self.assertEqual(code, 0, out)
        self.assertEqual(len(document.load(d)["strokes"]), 4)

        code, out = run("sheet", d, "-o", self.tmp / "sheet.png", "--try", strokes, "--around", 10, "--cols", 2,
                        "--json")
        self.assertEqual(code, 0, out)
        self.assertEqual(len(json.loads(out)["tiles"]), 4)

        doc = document.load(d)
        doc2, res = batch.apply_commands(doc, [{"op": "curves.add", "spec": str(curves)}])
        self.assertEqual(len(doc2["strokes"]), 4)

    def test_bad_light(self):
        c = write(self.tmp / "c.json", {"format": "drawsmith.curves/1", "curves": [
            {"id": "a", "chain": [[0, 0], [10, 5], [20, 0]], "light": {"from": [0, 0]}}]})
        code, out = run("curve", c)
        self.assertEqual(code, 1)
        self.assertIn("light.from", out)

    def test_bad_mass_spec(self):
        spec = write(self.tmp / "m.json", {"format": "drawsmith.masses/1",
                                            "masses": [{"name": "x", "axis": ["nope", "top"], "front": [0, 0, 1],
                                                        "out": [1, 0, 0], "section": "limb"}]})
        code, _ = run("mass", self.body(), FIX / "stick.pose.json", spec, "-o", self.tmp / "o.json")
        self.assertEqual(code, 1)


class MeasureOpsTest(unittest.TestCase):
    def doc(self):
        C = circle(200, 200, 100, 240).tolist()
        sq = [[0, 0], [100, 0], [100, 100], [0, 100], [0, 0]]
        mk = lambda i, p: {"id": i, "layer": "line", "points": p, "width": 1, "alpha": 1, "brush": {}, "source": {}}
        return {"strokes": [mk("ring", C + C[:1]), mk("sq", sq)], "landmarks": {}, "layers": [{"id": "line"}]}

    def test_bend_reversals_join(self):
        d = self.doc()
        corner = lambda s: expr.evaluate(d, {"op": "bend", "of": f"stroke:{s}", "get": "corner_deg"})[0].value
        self.assertLess(corner("ring"), 5)
        self.assertGreater(corner("sq"), 60)
        rv, _ = expr.evaluate(d, {"op": "reversals", "of": "stroke:ring"})
        self.assertEqual(rv.value, 0)
        arc = circle(200, 200, 100, 240)[20:60].tolist()
        d["strokes"].append({**d["strokes"][0], "id": "arc", "points": arc})
        jv, _ = expr.evaluate(d, {"op": "join", "of": "stroke:arc", "base": "stroke:ring"})
        self.assertLess(jv.value, 5)


if __name__ == "__main__":
    unittest.main()
