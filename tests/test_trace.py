"""선 출처 조회 검사 (t22, AC "출처 조회", ARCHITECTURE.md D-11)."""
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
from drawsmith.drawing.document import DrawingError
from drawsmith.render import compose, trace


def stroke(sid, layer="line", points=((20, 60), (180, 60)), width=6.0, **extra):
    return {"id": sid, "layer": layer, "points": [list(p) for p in points], "width": width, **extra}


def rub(eid, layers=("line",), points=((100, 20), (100, 100)), width=10.0, **extra):
    return {"id": eid, "layers": list(layers), "points": [list(p) for p in points], "width": width, **extra}


SOURCE = {"why": "팔 바깥 윤곽", "rule": "R-002", "pose_key": "elbow.left.flex"}


def sample_doc():
    """선 3개(두 레이어, 하나는 브러시), 지우개 획 2개(하나는 선보다 먼저 그음)."""
    doc = document.new_drawing(200, 120, layers=[("structure", True), ("line", True)])
    edit.add_erasers(doc, [rub("erase/early/0", points=((60, 20), (60, 100)))])
    edit.add_strokes(doc, [
        stroke("line/arm/outer/0", source=SOURCE),
        stroke("structure/arm/mass/0", "structure", ((20, 64), (180, 64)), 8.0),
        stroke("line/arm/inner/0", points=((20, 66), (180, 66)), width=4.0,
               brush={"jitter": 0.6, "passes": 2, "wobble": 1.0}),
    ])
    edit.add_erasers(doc, [rub("erase/arm/fix/0", source={"why": "팔꿈치 위치 수정"}, strength=0.7)])
    return doc


class TraceIdTest(unittest.TestCase):
    def test_stroke_source_layer_and_covering_erasers(self):
        """넣을 때 붙인 출처, 레이어, 그 선을 덮은 지우개 획이 나온다 (AC "출처 조회")."""
        doc = sample_doc()
        r = trace.trace_id(doc, "line/arm/outer/0")
        self.assertEqual(r["kind"], "stroke")
        self.assertEqual(r["source"], SOURCE)
        self.assertEqual(r["layer"], "line")
        self.assertTrue(r["visible"])
        # 먼저 그은 지우개 획(erase/early/0)은 이 선을 덮지 않는다.
        self.assertEqual([e["id"] for e in r["erasers"]], ["erase/arm/fix/0"])
        self.assertEqual(r["erasers"][0]["source"], {"why": "팔꿈치 위치 수정"})
        self.assertEqual(r["erasers"][0]["strength"], 0.7)
        self.assertGreater(r["erasers"][0]["pixels"], 0)

    def test_other_layer_not_covered(self):
        r = trace.trace_id(sample_doc(), "structure/arm/mass/0")
        self.assertEqual(r["erasers"], [])
        self.assertIsNone(r["source"])

    def test_bbox_overlap_without_pixel_overlap_is_not_covering(self):
        """바운딩 박스만 겹치고 덮임이 겹치지 않으면 덮은 것이 아니다."""
        doc = document.new_drawing(200, 120, layers=[("line", True)])
        edit.add_strokes(doc, [stroke("a", points=((20, 20), (180, 100)), width=2.0)])
        edit.add_erasers(doc, [rub("e", points=((20, 100), (40, 95)), width=2.0)])
        self.assertEqual(trace.trace_id(doc, "a")["erasers"], [])

    def test_eraser_lists_covered_strokes(self):
        r = trace.trace_id(sample_doc(), "erase/arm/fix/0")
        self.assertEqual(r["kind"], "eraser")
        self.assertEqual([s["id"] for s in r["strokes"]], ["line/arm/outer/0", "line/arm/inner/0"])
        self.assertEqual(trace.trace_id(sample_doc(), "erase/early/0")["strokes"], [])

    def test_unknown_id(self):
        with self.assertRaises(DrawingError):
            trace.trace_id(sample_doc(), "line/none/0")


class TraceAtTest(unittest.TestCase):
    def test_ink_split_matches_render(self):
        """선마다 나눈 잉크의 합이 렌더 잉크와 같다 (겹침, 브러시, 지우개, 레이어 포함)."""
        doc = sample_doc()
        ink = compose.render_ink(doc)
        for x, y in [(30, 60), (100, 60), (100, 64), (100, 66), (60, 60), (150, 66), (5, 5)]:
            r = trace.trace_at(doc, x + 0.5, y + 0.5)
            self.assertAlmostEqual(r["ink"], ink[y, x], places=12, msg=(x, y))
            self.assertAlmostEqual(sum(s["ink"] for s in r["strokes"]), ink[y, x], places=12, msg=(x, y))

    def test_erased_by_and_order(self):
        doc = sample_doc()
        r = trace.trace_at(doc, 100, 60)
        ids = [s["id"] for s in r["strokes"]]
        self.assertIn("line/arm/outer/0", ids)
        outer = r["strokes"][ids.index("line/arm/outer/0")]
        self.assertEqual(outer["erased_by"], ["erase/arm/fix/0"])
        self.assertEqual(outer["source"], SOURCE)
        self.assertEqual(r["strokes"], sorted(r["strokes"], key=lambda s: (-s["ink"], s["order"])))

    def test_empty_pixel_and_hidden_layer(self):
        doc = sample_doc()
        self.assertEqual(trace.trace_at(doc, 5, 5)["strokes"], [])
        edit.set_layer_visible(doc, "structure", False)
        r = trace.trace_at(doc, 30, 64)
        self.assertNotIn("structure/arm/mass/0", [s["id"] for s in r["strokes"]])
        self.assertEqual(r["layers"], ["line"])

    def test_outside_canvas(self):
        for x, y in [(-0.5, 10), (200, 10), (10, 120), (float("nan"), 0)]:
            with self.assertRaises(DrawingError):
                trace.trace_at(sample_doc(), x, y)


class PrefilterTest(unittest.TestCase):
    """닿는 범위로 먼저 걸러도 결과가 같아야 한다."""

    def test_coverage_stays_inside_reach_box(self):
        rng = np.random.default_rng(7)
        for i in range(60):
            n = int(rng.integers(2, 12))
            pts = rng.uniform(40, 360, size=(n, 2)).round(2)
            widths = rng.uniform(0.5, 9.0, size=n).round(2)
            brush = {"taper": [float(rng.uniform(0, 0.5)), float(rng.uniform(0, 0.5))],
                     "jitter": float(rng.choice([0.0, 0.5, 1.0])), "passes": int(rng.integers(1, 9)),
                     "wobble": float(rng.choice([0.0, 3.0, 20.0]))}
            s = stroke(f"line/r/{i}", points=pts.tolist(), width=widths.tolist(), brush=brush)
            x0, y0, x1, y1 = trace._stroke_box(s)
            cov, (oy, ox) = trace._stroke_tile(s, 400, 400)
            if cov is None:
                continue
            ys, xs = np.nonzero(cov > 0.0)
            self.assertTrue(np.all(xs + ox + 0.5 >= x0) and np.all(xs + ox + 0.5 <= x1), brush)
            self.assertTrue(np.all(ys + oy + 0.5 >= y0) and np.all(ys + oy + 0.5 <= y1), brush)

    def test_many_strokes_same_as_unfiltered(self):
        # 같은지는 선 수와 상관없다. 속도는 changelog의 벤치 숫자로 본다 (검사 시간을 줄이려고 800개).
        rng = np.random.default_rng(11)
        doc = document.new_drawing(400, 300, layers=[("structure", True), ("line", True)])
        strokes = []
        for i in range(800):
            c = rng.uniform(0, [400, 300])
            d = rng.uniform(-12, 12, size=2)
            strokes.append(stroke(f"line/hatch/{i}", "line" if i % 3 else "structure",
                                  points=[(c - d).round(2).tolist(), (c + d).round(2).tolist()], width=1.5,
                                  brush={"jitter": 0.4, "passes": 2}))
        edit.add_strokes(doc, strokes)
        edit.add_erasers(doc, [rub("erase/fix/0", points=((150, 100), (250, 200)), width=30.0, strength=0.6)])
        ink = compose.render_ink(doc)
        for x, y in [(200.3, 150.7), (10.0, 10.0), (399.5, 299.5), (160.0, 110.0)]:
            fast = trace.trace_at(doc, x, y)
            self.assertEqual(fast, trace.trace_at(doc, x, y, _prefilter=False))
            self.assertAlmostEqual(sum(r["ink"] for r in fast["strokes"]), ink[int(y), int(x)], places=12)


class TraceCliTest(unittest.TestCase):
    def run_cli(self, *argv):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = cli.main(list(argv))
        return code, out.getvalue(), err.getvalue()

    def test_cli(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = str(Path(tmp) / "a.drawing.json")
            document.save(sample_doc(), path)
            code, out, _ = self.run_cli("trace", path, "line/arm/outer/0", "--json")
            self.assertEqual(code, 0)
            data = json.loads(out)
            self.assertTrue(data["ok"])
            self.assertEqual(data["source"], SOURCE)
            self.assertEqual([e["id"] for e in data["erasers"]], ["erase/arm/fix/0"])

            code, out, _ = self.run_cli("trace", path, "--at", "100", "60", "--json")
            self.assertEqual(code, 0)
            self.assertIn("line/arm/outer/0", [s["id"] for s in json.loads(out)["strokes"]])

            for argv in (("trace", path, "line/arm/outer/0"), ("trace", path, "erase/arm/fix/0"),
                         ("trace", path, "--at", "100", "60")):
                code, out, _ = self.run_cli(*argv)
                self.assertEqual(code, 0)
                self.assertTrue(out.startswith("trace: "))

            code, out, _ = self.run_cli("trace", path, "nope", "--json")
            self.assertEqual(code, cli.FAILED)
            self.assertEqual(json.loads(out)["where"], "선ID")
            code, _, err = self.run_cli("trace", path, "--at", "999", "0")
            self.assertEqual(code, cli.FAILED)
            self.assertIn("--at", err)


if __name__ == "__main__":
    unittest.main()
