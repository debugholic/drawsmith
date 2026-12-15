"""그림 파일과 편집, 명령 묶음 검사 (t36, ARCHITECTURE.md D-04, D-16)."""
from __future__ import annotations

import contextlib
import copy
import io
import json
import tempfile
import unittest
from pathlib import Path

from drawsmith import cli
from drawsmith.drawing import document, edit
from drawsmith.drawing.document import DrawingError
from drawsmith.io import batch


def stroke(sid, layer="line", points=((10, 10), (50, 40)), width=2.0, **extra):
    return {"id": sid, "layer": layer, "points": [list(p) for p in points], "width": width, **extra}


def rounded(bbox):
    return [round(v, 6) for v in bbox]


def sample_doc():
    doc = document.new_drawing(200, 100, paper=True, layers=[("gesture", True), ("line", True)])
    edit.add_strokes(doc, [stroke("gesture/spine/curve/0", "gesture", width=[1, 3]),
                           stroke("line/arm.left.upper/outer/0", alpha=[0.5, 1.0], source={"note": "바깥"})])
    edit.set_landmark(doc, "heel.left", [60.5, 90.0])
    return doc


class ValidateTest(unittest.TestCase):
    def where(self, mutate):
        doc = sample_doc()
        mutate(doc)
        with self.assertRaises(DrawingError) as cm:
            document.validate(doc)
        return cm.exception.where

    def test_sample_is_valid(self):
        document.validate(sample_doc())

    def test_error_paths(self):
        cases = {
            "format": lambda d: d.update(format="drawsmith.drawing/0"),
            "canvas.width": lambda d: d["canvas"].update(width=0),
            "canvas.paper.texture": lambda d: d["canvas"]["paper"].update(texture="yes"),
            "layers[1].id": lambda d: d["layers"][1].update(id="gesture"),
            "landmarks.heel.left": lambda d: d["landmarks"].update({"heel.left": [1]}),
            "strokes[1].layer": lambda d: d["strokes"][1].update(layer="contour"),
            "strokes[1].width": lambda d: d["strokes"][1].update(width=[1, 2, 3]),
            "strokes[1].alpha[0]": lambda d: d["strokes"][1].update(alpha=[1.5, 1.0]),
            "strokes[0].points[1]": lambda d: d["strokes"][0]["points"].__setitem__(1, [1, float("nan")]),
            "strokes[0].colour": lambda d: d["strokes"][0].update(colour="red"),
            "strokes[1].id": lambda d: d["strokes"][1].update(id=d["strokes"][0]["id"]),
            "strokes[1].order": lambda d: d["strokes"][1].update(order=0),
            "strokes[0].brush": lambda d: d["strokes"][0].update(brush=[1]),
            "extra": lambda d: d.update(extra=1),
        }
        for where, mutate in cases.items():
            with self.subTest(where=where):
                self.assertEqual(self.where(mutate), where)

    def test_eraser_shares_id_space(self):
        def mutate(d):
            d["erasers"].append({"id": d["strokes"][0]["id"], "layers": ["line"], "order": 9,
                                 "points": [[0, 0]], "width": 4})
        self.assertEqual(self.where(mutate), "erasers[0].id")


class SaveLoadTest(unittest.TestCase):
    def test_round_trip_and_same_bytes(self):
        doc = sample_doc()
        with tempfile.TemporaryDirectory() as tmp:
            a, b = Path(tmp, "a.json"), Path(tmp, "b.json")
            document.save(doc, a)
            loaded = document.load(a)
            self.assertEqual(loaded, doc)
            document.save(loaded, b)
            self.assertEqual(a.read_bytes(), b.read_bytes())
            document.save(loaded, a)
            self.assertEqual(a.read_bytes(), b.read_bytes())
            self.assertEqual(sorted(p.name for p in Path(tmp).iterdir()), ["a.json", "b.json"])

    def test_key_order_does_not_change_bytes(self):
        doc = sample_doc()
        shuffled = json.loads(json.dumps(doc))
        shuffled["strokes"] = [dict(reversed(list(s.items()))) for s in shuffled["strokes"]]
        shuffled = dict(reversed(list(shuffled.items())))
        self.assertEqual(document.dumps(doc), document.dumps(shuffled))

    def test_invalid_doc_is_not_written(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp, "a.json")
            document.save(sample_doc(), path)
            before = path.read_bytes()
            bad = sample_doc()
            bad["strokes"][0]["width"] = -1
            with self.assertRaises(DrawingError):
                document.save(bad, path)
            self.assertEqual(path.read_bytes(), before)

    def test_load_errors(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp, "a.json")
            with self.assertRaises(DrawingError):
                document.load(path)
            path.write_text("{", encoding="utf-8")
            with self.assertRaises(DrawingError):
                document.load(path)


class EditTest(unittest.TestCase):
    def test_add_assigns_order_and_reports(self):
        doc = sample_doc()
        r = edit.add_strokes(doc, stroke("line/leg/outer/0", points=[(100, 20), (120, 80)], width=4))
        self.assertEqual(r.changed, ["line/leg/outer/0"])
        self.assertEqual(rounded(r.bbox), [97.49, 17.49, 122.51, 82.51])  # 반지름 2 + 안티에일리어싱 0.5 + 여유 0.01
        self.assertEqual([s["order"] for s in doc["strokes"]], [0, 1, 2])

    def test_add_rejects_duplicates_and_leaves_doc(self):
        doc = sample_doc()
        before = copy.deepcopy(doc)
        for batch_ in ([stroke("line/arm.left.upper/outer/0")],
                       [stroke("x/a/b/0"), stroke("x/a/b/0")],
                       [stroke("x/a/b/1", order=5)]):
            with self.subTest(batch=batch_), self.assertRaises(DrawingError):
                edit.add_strokes(doc, batch_)
            self.assertEqual(doc, before)

    def test_remove(self):
        doc = sample_doc()
        with self.assertRaises(DrawingError) as cm:
            edit.remove_strokes(doc, ["gesture/spine/curve/0", "nope"])
        self.assertEqual(cm.exception.where, "ids[1]")
        self.assertEqual(len(doc["strokes"]), 2)
        r = edit.remove_strokes(doc, ["gesture/spine/curve/0"])
        self.assertEqual(rounded(r.bbox), [7.99, 7.99, 52.01, 42.01])
        self.assertEqual([s["id"] for s in doc["strokes"]], ["line/arm.left.upper/outer/0"])
        r = edit.add_strokes(doc, stroke("gesture/spine/curve/0", "gesture"))
        self.assertEqual(doc["strokes"][-1]["order"], 2)

    def test_landmark_and_layers(self):
        doc = sample_doc()
        edit.set_landmark(doc, "head.top", [100, 5])
        self.assertEqual(list(doc["landmarks"]), ["head.top", "heel.left"])
        with self.assertRaises(DrawingError):
            edit.set_landmark(doc, "Heel", [1, 2])
        edit.add_layer(doc, "explore", False)
        with self.assertRaises(DrawingError):
            edit.add_layer(doc, "explore")
        self.assertIsNone(edit.set_layer_visible(doc, "line", True).bbox)
        self.assertEqual(rounded(edit.set_layer_visible(doc, "gesture", False).bbox), [7.99, 7.99, 52.01, 42.01])
        with self.assertRaises(DrawingError):
            edit.set_layer_visible(doc, "contour", True)
        document.validate(doc)


class BatchTest(unittest.TestCase):
    def write(self, tmp, commands, name="c.json"):
        path = Path(tmp, name)
        path.write_text(json.dumps({"format": batch.FORMAT, "commands": commands}), encoding="utf-8")
        return path

    def test_apply_all_or_nothing(self):
        with tempfile.TemporaryDirectory() as tmp:
            drawing = Path(tmp, "a.json")
            document.save(sample_doc(), drawing)
            before = drawing.read_bytes()
            bad = self.write(tmp, [
                {"op": "layer.add", "id": "explore"},
                {"op": "stroke.add", "strokes": [stroke("explore/a/b/0", "explore")]},
                {"op": "stroke.remove", "ids": ["nope"]},
            ])
            with self.assertRaises(DrawingError) as cm:
                batch.apply_file(drawing, bad)
            self.assertEqual(cm.exception.where, "commands[2].ids[0]")
            self.assertEqual(drawing.read_bytes(), before)

            good = self.write(tmp, [
                {"op": "layer.add", "id": "explore", "visible": False},
                {"op": "stroke.add", "strokes": [stroke("explore/a/b/0", "explore")]},
                {"op": "landmark.set", "name": "knee.left", "at": [70, 60]},
                {"op": "layer.set", "id": "gesture", "visible": False},
            ], "good.json")
            r = batch.apply_file(drawing, good)
            self.assertEqual(r.changed, ["explore", "explore/a/b/0", "knee.left", "gesture"])
            doc = document.load(drawing)
            self.assertEqual(doc["strokes"][-1]["order"], 2)
            self.assertFalse(doc["layers"][0]["visible"])

    def test_command_errors(self):
        doc = sample_doc()
        cases = {
            "commands[0].op": [{"op": "stroke.paint"}],
            "commands[0].ids": [{"op": "stroke.remove"}],
            "commands[0].colour": [{"op": "layer.add", "id": "x", "colour": 1}],
            "commands[1]": [{"op": "layer.add", "id": "x"}, "layer.add"],
        }
        for where, commands in cases.items():
            with self.subTest(where=where), self.assertRaises(DrawingError) as cm:
                batch.apply_commands(doc, commands)
            self.assertEqual(cm.exception.where, where)
        with self.assertRaises(DrawingError) as cm:
            batch.apply_commands(doc, [{"op": "erase.stroke"}])
        self.assertIn("erase.add", cm.exception.message)
        self.assertEqual(doc, sample_doc())


class CliTest(unittest.TestCase):
    def run_cli(self, *argv):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = cli.main(list(argv))
        return code, out.getvalue(), err.getvalue()

    def test_commands_with_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            drawing, strokes = str(Path(tmp, "a.json")), Path(tmp, "s.json")
            code, out, _ = self.run_cli("new", drawing, "--size", "200", "100", "--layer", "line",
                                        "--layer", "explore:hidden", "--json")
            self.assertEqual((code, json.loads(out)["ok"]), (0, True))
            self.assertEqual(self.run_cli("new", drawing, "--size", "200", "100")[0], 1)

            strokes.write_text(json.dumps(stroke("line/a/b/0")), encoding="utf-8")
            code, out, _ = self.run_cli("stroke", "add", drawing, str(strokes), "--json")
            self.assertEqual(json.loads(out), {"ok": True, "command": "stroke add",
                                               "changed": ["line/a/b/0"], "bbox": [8.49, 8.49, 51.51, 41.51]})
            code, out, _ = self.run_cli("stroke", "add", drawing, str(strokes), "--json")
            self.assertEqual(code, 1)
            self.assertEqual(json.loads(out)["where"], "strokes[0].id")

            self.assertEqual(self.run_cli("landmark", "set", drawing, "heel.left", "1", "2", "--json")[0], 0)
            self.assertEqual(self.run_cli("stroke", "remove", drawing, "line/a/b/0", "--json")[0], 0)
            doc = document.load(drawing)
            self.assertEqual((doc["strokes"], doc["landmarks"]), ([], {"heel.left": [1.0, 2.0]}))

    def test_bad_size_reports_option(self):
        with tempfile.TemporaryDirectory() as tmp:
            code, out, _ = self.run_cli("new", str(Path(tmp, "a.json")), "--size", "0", "10", "--json")
            self.assertEqual((code, json.loads(out)["where"]), (1, "--size"))
            self.assertFalse(Path(tmp, "a.json").exists())

    def test_not_implemented_still_exit_3(self):
        self.assertEqual(self.run_cli("diff", "a.png", "b.png")[0], cli.NOT_IMPLEMENTED)


if __name__ == "__main__":
    unittest.main()
