"""그림 파일 렌더 검사 (t23, AC "결정성", ARCHITECTURE.md D-04, D-07)."""
from __future__ import annotations

import contextlib
import copy
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from drawsmith import cli
from drawsmith.drawing import document, edit
from drawsmith.drawing.document import DrawingError
from drawsmith.render import compose, paper
from drawsmith.render.raster import rasterize

ROOT = Path(__file__).resolve().parent.parent


def stroke(sid, layer="line", points=((20, 20), (120, 80)), width=3.0, **extra):
    return {"id": sid, "layer": layer, "points": [list(p) for p in points], "width": width, **extra}


def sample_doc(texture=True):
    doc = document.new_drawing(160, 120, paper=texture,
                               layers=[("gesture", False), ("structure", True), ("line", True)])
    edit.add_strokes(doc, [
        stroke("gesture/spine/curve/0", "gesture", ((80, 10), (70, 110)), 2.0),
        stroke("structure/chest/mass/0", "structure", ((30, 30), (90, 40), (130, 90)), [2, 4, 2],
               alpha=0.6, brush={"jitter": 0.5, "passes": 2}),
        stroke("line/arm.left.upper/outer/0", "line", ((20, 100), (140, 20)), [1, 3],
               brush={"taper": [0.1, 0.3], "wobble": 1.5}),
    ])
    return doc


class RenderTest(unittest.TestCase):
    def test_twice_identical(self):
        doc = sample_doc()
        doc["labels"].append({"text": "걷기 · 측면", "at": [8, 8]})
        a, b = compose.render(doc), compose.render(copy.deepcopy(doc))
        self.assertEqual(a.image.tobytes(), b.image.tobytes())
        self.assertEqual(a.ink.tobytes(), b.ink.tobytes())

    def test_hidden_layer_excluded(self):
        doc = sample_doc()
        r = compose.render(doc)
        self.assertEqual(r.layers, ["structure", "line"])
        self.assertEqual(r.strokes, 2)
        without = copy.deepcopy(doc)
        without["strokes"] = [s for s in without["strokes"] if s["layer"] != "gesture"]
        self.assertEqual(r.ink.tobytes(), compose.render_ink(without).tobytes())

    def test_layers_override_visibility_in_file_order(self):
        doc = sample_doc()
        r = compose.render(doc, ["line", "gesture"])
        self.assertEqual(r.layers, ["gesture", "line"])
        self.assertEqual(r.strokes, 2)
        self.assertEqual(compose.render(doc, []).ink.max(), 0.0)

    def test_unknown_layer(self):
        with self.assertRaises(DrawingError) as cm:
            compose.render(sample_doc(), ["nope"])
        self.assertEqual(cm.exception.where, "--layers")

    def test_bad_brush_key_has_path(self):
        doc = sample_doc()
        doc["strokes"][0]["brush"] = {"jiter": 0.2}
        with self.assertRaises(DrawingError) as cm:
            compose.render(doc)
        self.assertEqual(cm.exception.where, "strokes[0].brush")
        doc["strokes"][0]["brush"] = {"passes": 0}
        with self.assertRaises(DrawingError) as cm:
            compose.render(doc)
        self.assertEqual(cm.exception.where, "strokes[0].brush.passes")

    def test_no_brush_matches_rasterizer(self):
        doc = document.new_drawing(160, 120, layers=[("line", True)])
        edit.add_strokes(doc, [stroke("a", width=[1, 4], alpha=0.7), stroke("b", points=((10, 90), (150, 90)))])
        expected = rasterize([
            (np.array([[20, 20], [120, 80]], float), np.array([1.0, 4.0]), np.array([0.7, 0.7])),
            (np.array([[10, 90], [150, 90]], float), np.array([3.0, 3.0]), np.array([1.0, 1.0])),
        ], 160, 120)
        self.assertEqual(compose.render_ink(doc).tobytes(), expected.tobytes())

    def test_order_within_layer_and_layers_multiply(self):
        doc = document.new_drawing(60, 20, layers=[("a", True), ("b", True)])
        edit.add_strokes(doc, [stroke("x", "a", ((5, 10), (55, 10)), 6.0, alpha=0.5),
                               stroke("y", "b", ((5, 10), (55, 10)), 6.0, alpha=0.5)])
        self.assertAlmostEqual(float(compose.render_ink(doc)[10, 30]), 0.75)

    def test_labels_and_paper_do_not_touch_ink(self):
        doc = sample_doc()
        base = compose.render(doc)
        doc2 = copy.deepcopy(doc)
        doc2["labels"].append({"text": "라벨", "at": [10, 90]})
        doc2["canvas"]["paper"] = {"texture": True, "seed": "다른 종이"}
        other = compose.render(doc2)
        self.assertEqual(base.ink.tobytes(), other.ink.tobytes())
        self.assertGreater(other.label.max(), 0.5)
        self.assertEqual(base.label.max(), 0.0)
        ys, xs = np.nonzero(other.label)
        self.assertGreaterEqual(xs.min(), 10)
        self.assertGreaterEqual(ys.min(), 90)

    def test_label_font_is_bundled(self):
        self.assertTrue(compose.FONT_PATH.is_file())
        self.assertEqual(compose.FONT_PATH.name, "NotoSansKR-Regular.otf")

    def test_ink_locality(self):
        doc = sample_doc()
        before = compose.render_ink(doc)
        new = stroke("line/leg.left/outer/0", points=((100, 100), (130, 110)), width=4.0)
        edit.add_strokes(doc, [new])
        after = compose.render_ink(doc)
        x0, y0, x1, y1 = document.stroke_bbox(doc["strokes"][-1])
        pad = 4.0
        mask = np.ones_like(before, dtype=bool)
        mask[max(int(y0 - pad), 0):int(y1 + pad) + 1, max(int(x0 - pad), 0):int(x1 + pad) + 1] = False
        self.assertTrue(np.array_equal(before[mask], after[mask]))
        self.assertFalse(np.array_equal(before, after))

    def test_empty_drawing_is_paper(self):
        doc = document.new_drawing(40, 30, layers=[("line", True)])
        img = compose.render(doc).image
        self.assertEqual(len(np.unique(img.reshape(-1, 3), axis=0)), 1)
        self.assertEqual(tuple(img[0, 0]), tuple(round(v * 255) for v in paper.PAPER_RGB))

    def test_paper_seed(self):
        a = paper.paper_rgb(50, 40, {"texture": True, "seed": "paper"})
        b = paper.paper_rgb(50, 40, {"texture": True})
        c = paper.paper_rgb(50, 40, {"texture": True, "seed": "other"})
        self.assertEqual(a.tobytes(), b.tobytes())
        self.assertNotEqual(a.tobytes(), c.tobytes())
        self.assertAlmostEqual(float((a - np.array(paper.PAPER_RGB)).std()), paper.GRAIN_SIGMA, delta=0.003)

    def test_full_ink_is_dark(self):
        doc = document.new_drawing(30, 30, layers=[("line", True)])
        edit.add_strokes(doc, [stroke("a", points=((0, 15), (30, 15)), width=20.0)])
        px = compose.render(doc).image[15, 15]
        expected = [round((compose.INK_OPACITY * c + (1 - compose.INK_OPACITY) * p) * 255)
                    for c, p in zip(compose.INK_RGB, paper.PAPER_RGB)]
        self.assertTrue(np.all(np.abs(px.astype(int) - expected) <= 1))

    def test_eraser_counted_only_on_shown_layers(self):
        doc = sample_doc()
        doc["erasers"].append({"id": "erase/x/cut/0", "layers": ["line"], "order": 10,
                               "points": [[10, 10], [20, 20]], "width": 4})
        document.validate(doc)
        self.assertEqual((compose.render(doc).erasers, compose.render(doc).warnings), (1, []))
        self.assertEqual(compose.render(doc, ["gesture"]).erasers, 0)


class RenderCliTest(unittest.TestCase):
    def run_cli(self, *argv):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = cli.main(list(argv))
        return code, out.getvalue(), err.getvalue()

    def test_render_writes_png_and_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            f, png = Path(tmp, "a.drawing.json"), Path(tmp, "out", "a.png")
            document.save(sample_doc(), f)
            code, out, _ = self.run_cli("render", str(f), "-o", str(png), "--json")
            self.assertEqual(code, 0)
            rep = json.loads(out)
            self.assertEqual(rep["size"], [160, 120])
            self.assertEqual(rep["layers"], ["structure", "line"])
            self.assertEqual(rep["passes"], 3)
            for key in ("load", "check", "ink", "labels", "paper", "compose", "save", "total"):
                self.assertIn(key, rep["seconds"])
            with Image.open(png) as im:
                self.assertEqual((im.mode, im.size), ("RGB", (160, 120)))
                self.assertEqual(compose.image_digest(np.asarray(im)), rep["pixels_sha256"])

    def test_error_writes_nothing(self):
        with tempfile.TemporaryDirectory() as tmp:
            f, png = Path(tmp, "a.drawing.json"), Path(tmp, "a.png")
            doc = sample_doc()
            doc["strokes"][1]["brush"] = {"taper": [0.8, 0.8]}
            document.save(doc, f)
            code, out, _ = self.run_cli("render", str(f), "-o", str(png), "--json")
            self.assertEqual(code, 1)
            self.assertEqual(json.loads(out)["where"], "strokes[1].brush.taper")
            self.assertFalse(png.exists())

    def test_separate_process_same_pixels(self):
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp, "a.drawing.json")
            doc = sample_doc()
            doc["labels"].append({"text": "콘트라포스토 · 정면", "at": [6, 6]})
            document.save(doc, f)
            digests = []
            for seed in ("1", "2"):
                env = {**os.environ, "PYTHONHASHSEED": seed, "PYTHONPATH": str(ROOT)}
                res = subprocess.run([sys.executable, "-m", "drawsmith", "render", str(f),
                                      "-o", str(Path(tmp, f"{seed}.png")), "--json"],
                                     capture_output=True, text=True, env=env, cwd=tmp, check=True)
                digests.append(json.loads(res.stdout)["pixels_sha256"])
            self.assertEqual(digests[0], digests[1])
            self.assertEqual(Path(tmp, "1.png").read_bytes(), Path(tmp, "2.png").read_bytes())


if __name__ == "__main__":
    unittest.main()
