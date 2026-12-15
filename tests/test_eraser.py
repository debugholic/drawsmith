"""지우개 검사 (t34, AC "지우개 획", ARCHITECTURE.md D-15)."""
from __future__ import annotations

import contextlib
import copy
import io
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from drawsmith import cli
from drawsmith.drawing import document, edit
from drawsmith.drawing.document import DrawingError
from drawsmith.io import batch
from drawsmith.render import compose, eraser, paper
from drawsmith.render.raster import InkCanvas, stroke_coverage


def stroke(sid, layer="line", points=((20, 60), (180, 60)), width=6.0, **extra):
    return {"id": sid, "layer": layer, "points": [list(p) for p in points], "width": width, **extra}


def rub(eid, layers=("line",), points=((100, 20), (100, 100)), width=10.0, **extra):
    return {"id": eid, "layers": list(layers), "points": [list(p) for p in points], "width": width, **extra}


def base_doc():
    doc = document.new_drawing(200, 120, paper=True, layers=[("structure", True), ("line", True)])
    edit.add_strokes(doc, [stroke("line/arm/outer/0"), stroke("structure/arm/mass/0", "structure",
                                                              ((20, 70), (180, 70)), 4.0)])
    return doc


class EraserStrokeTest(unittest.TestCase):
    def test_only_covered_part_changes(self):
        """지우개 획이 지난 부분만 연해지고, 그 밖의 잉크는 정확히 그대로다 (AC "지우개 획")."""
        doc = base_doc()
        before = compose.render_ink(doc)
        edit.add_erasers(doc, rub("erase/arm/cut/0", layers=["line"]))
        after = compose.render_ink(doc)
        cov, (y0, x0) = stroke_coverage(np.array([[100.0, 20.0], [100.0, 100.0]]), np.full(2, 10.0),
                                        np.ones(2), 200, 120)
        touched = np.zeros_like(before, dtype=bool)
        touched[y0:y0 + cov.shape[0], x0:x0 + cov.shape[1]] = cov > 0
        self.assertTrue(np.array_equal(before[~touched], after[~touched]))
        self.assertLess(after[60, 100], 0.05 * before[60, 100] + 1e-12)
        self.assertGreater(after[60, 30], 0.9)

    def test_twice_identical(self):
        doc = base_doc()
        edit.add_erasers(doc, rub("erase/arm/cut/0", strength=0.5, mark=True))
        a, b = compose.render(doc), compose.render(copy.deepcopy(doc))
        self.assertEqual(a.image.tobytes(), b.image.tobytes())

    def test_strength_formula(self):
        """잉크 × (1 − 덮임 × 세기). 세기 0이면 그대로, 부분 세기면 비례해 연해진다."""
        doc = base_doc()
        before = compose.render_ink(doc, ["line"])
        for strength in (0.0, 0.4):
            d = copy.deepcopy(doc)
            edit.add_erasers(d, rub(f"erase/arm/lift/{strength}", strength=strength, width=40))
            after = compose.render_ink(d, ["line"])
            self.assertAlmostEqual(float(after[60, 100]), float(before[60, 100]) * (1 - strength), places=12)

    def test_only_target_layers(self):
        doc = base_doc()
        before = compose.render_ink(doc, ["structure"])
        edit.add_erasers(doc, rub("erase/arm/cut/0", layers=["line"], width=40))
        self.assertEqual(compose.render_ink(doc, ["structure"]).tobytes(), before.tobytes())
        edit.add_erasers(doc, rub("erase/arm/cut/1", layers=["structure", "line"], width=40))
        self.assertLess(compose.render_ink(doc, ["structure"])[70, 100], 1e-9)

    def test_only_earlier_strokes(self):
        """지우개 획은 자기보다 먼저 그은 선만 지운다. 나중에 그은 선은 그대로다."""
        doc = document.new_drawing(200, 120, layers=[("line", True)])
        edit.add_erasers(doc, rub("erase/x/cut/0", width=40))
        edit.add_strokes(doc, stroke("line/arm/outer/0"))
        ref = document.new_drawing(200, 120, layers=[("line", True)])
        edit.add_strokes(ref, stroke("line/arm/outer/0"))
        self.assertEqual(compose.render_ink(doc).tobytes(), compose.render_ink(ref).tobytes())

    def test_erase_formula_on_canvas(self):
        c = InkCanvas(50, 50)
        c.draw(np.array([[0.0, 25.0], [50.0, 25.0]]), np.full(2, 8.0), np.full(2, 0.7))
        ink = c.ink()
        eraser.erase(c, rub("e", points=((25, 0), (25, 50)), width=12, strength=0.5))
        k, (y0, x0) = eraser.coverage(rub("e", points=((25, 0), (25, 50)), width=12, strength=0.5), 50, 50)
        full = np.zeros((50, 50))
        full[y0:y0 + k.shape[0], x0:x0 + k.shape[1]] = k
        np.testing.assert_allclose(c.ink(), ink * (1 - full), atol=1e-15)

    def test_mark_brightens_paper_only(self):
        doc = base_doc()
        edit.add_erasers(doc, rub("erase/arm/cut/0"))
        plain = compose.render(doc)
        marked_doc = copy.deepcopy(doc)
        marked_doc["erasers"][0]["mark"] = True
        marked = compose.render(marked_doc)
        self.assertEqual(plain.ink.tobytes(), marked.ink.tobytes())
        self.assertGreater(int(marked.image[30, 100].sum()), int(plain.image[30, 100].sum()))
        self.assertEqual(marked.image[30, 20].tobytes(), plain.image[30, 20].tobytes())
        hidden = compose.render(marked_doc, ["structure"])
        bare = paper.paper_rgb(200, 120, doc["canvas"]["paper"])
        self.assertEqual(hidden.image[30, 100].tobytes(), compose.composite(bare, hidden.ink, hidden.label)[30, 100].tobytes())


class EraseEditTest(unittest.TestCase):
    def test_add_assigns_order_and_bbox(self):
        doc = base_doc()
        r = edit.add_erasers(doc, rub("erase/arm/cut/0"))
        self.assertEqual((r.changed, [round(v, 6) for v in r.bbox]), (["erase/arm/cut/0"], [94.49, 14.49, 105.51, 105.51]))
        self.assertEqual(doc["erasers"][0]["order"], 2)

    def test_add_errors_leave_doc(self):
        doc = base_doc()
        before = copy.deepcopy(doc)
        cases = {
            "erasers[0].id": rub("line/arm/outer/0"),
            "erasers[0].layers[0]": rub("e/0", layers=["nope"]),
            "erasers[0].layers": rub("e/0", layers=["line", "line"]),
            "erasers[0].strength": rub("e/0", strength=1.5),
            "erasers[0].mark": rub("e/0", mark="yes"),
            "erasers[0].order": rub("e/0", order=3),
            "erasers[1].id": [rub("e/0"), rub("e/0")],
        }
        for where, value in cases.items():
            with self.subTest(where=where), self.assertRaises(DrawingError) as cm:
                edit.add_erasers(doc, value)
            self.assertEqual(cm.exception.where, where)
            self.assertEqual(doc, before)

    def test_remove_by_ids_and_prefix(self):
        doc = base_doc()
        edit.add_strokes(doc, stroke("line/arm/inner/0", points=((20, 90), (180, 90))))
        edit.add_erasers(doc, rub("line/arm/fix/0"))
        r = edit.erase_items(doc, prefix="line/arm/")
        self.assertEqual(r.changed, ["line/arm/outer/0", "line/arm/inner/0", "line/arm/fix/0"])
        self.assertEqual([s["id"] for s in doc["strokes"]], ["structure/arm/mass/0"])
        self.assertEqual(doc["erasers"], [])
        r = edit.erase_items(doc, ids=["structure/arm/mass/0"])
        self.assertEqual((r.changed, doc["strokes"]), (["structure/arm/mass/0"], []))

    def test_remove_errors(self):
        doc = base_doc()
        before = copy.deepcopy(doc)
        for kwargs, where in (({"prefix": "nope/"}, "prefix"), ({"prefix": ""}, "prefix"),
                              ({"ids": ["nope"]}, "ids[0]"), ({}, "")):
            with self.subTest(kwargs=kwargs), self.assertRaises(DrawingError) as cm:
                edit.erase_items(doc, **kwargs)
            self.assertEqual(cm.exception.where, where)
            self.assertEqual(doc, before)

    def test_removing_part_keeps_other_pixels(self):
        """부위 선을 빼면 다른 선 픽셀은 그대로다 (D-07)."""
        doc = base_doc()
        edit.add_strokes(doc, stroke("line/leg/outer/0", points=((20, 110), (180, 110)), width=4))
        r = edit.erase_items(copy.deepcopy(doc), prefix="line/arm/")
        ref = copy.deepcopy(doc)
        edit.erase_items(ref, prefix="line/arm/")
        before, after = compose.render_ink(doc), compose.render_ink(ref)
        x0, y0, x1, y1 = r.bbox
        outside = np.ones_like(before, dtype=bool)
        outside[max(int(y0) - 1, 0):int(y1) + 2, max(int(x0) - 1, 0):int(x1) + 2] = False
        self.assertTrue(np.array_equal(before[outside], after[outside]))


class EraseBatchAndCliTest(unittest.TestCase):
    def run_cli(self, *argv):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = cli.main(list(argv))
        return code, out.getvalue(), err.getvalue()

    def test_batch_ops(self):
        doc = base_doc()
        new, r = batch.apply_commands(doc, [
            {"op": "erase.add", "erasers": [rub("erase/arm/cut/0")]},
            {"op": "erase.prefix", "prefix": "structure/"},
            {"op": "erase.ids", "ids": ["erase/arm/cut/0"]},
        ])
        self.assertEqual(r.changed, ["erase/arm/cut/0", "structure/arm/mass/0", "erase/arm/cut/0"])
        self.assertEqual(([s["id"] for s in new["strokes"]], new["erasers"]), (["line/arm/outer/0"], []))
        with self.assertRaises(DrawingError) as cm:
            batch.apply_commands(doc, [{"op": "erase.add", "erasers": [rub("e/0", width=-1)]}])
        self.assertEqual(cm.exception.where, "commands[0].erasers[0].width")
        with self.assertRaises(DrawingError) as cm:
            batch.apply_commands(doc, [{"op": "erase.prefix", "prefix": "zzz"}])
        self.assertEqual(cm.exception.where, "commands[0].prefix")

    def test_cli(self):
        with tempfile.TemporaryDirectory() as tmp:
            drawing, path = Path(tmp, "a.json"), Path(tmp, "e.json")
            document.save(base_doc(), drawing)
            path.write_text(json.dumps([rub("erase/arm/cut/0")]), encoding="utf-8")
            code, out, _ = self.run_cli("erase", str(drawing), "--path", str(path), "--json")
            self.assertEqual(json.loads(out), {"ok": True, "command": "erase", "changed": ["erase/arm/cut/0"],
                                               "bbox": [94.49, 14.49, 105.51, 105.51]})
            code, out, _ = self.run_cli("render", str(drawing), "-o", str(Path(tmp, "a.png")), "--json")
            self.assertEqual((code, json.loads(out)["erasers"]), (0, 1))
            before = drawing.read_bytes()
            code, out, _ = self.run_cli("erase", str(drawing), "--prefix", "zzz", "--json")
            self.assertEqual((code, json.loads(out)["where"]), (1, "prefix"))
            self.assertEqual(drawing.read_bytes(), before)
            code, out, _ = self.run_cli("erase", str(drawing), "--stroke", "line/arm/outer/0",
                                        "erase/arm/cut/0", "--json")
            self.assertEqual((code, json.loads(out)["changed"]), (0, ["line/arm/outer/0", "erase/arm/cut/0"]))
            doc = document.load(drawing)
            self.assertEqual(([s["id"] for s in doc["strokes"]], doc["erasers"]), (["structure/arm/mass/0"], []))


if __name__ == "__main__":
    unittest.main()
