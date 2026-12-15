"""측정식, 규칙 파일 평가, measure·check 명령 검사 (t24, ARCHITECTURE.md D-04, D-10)."""
from __future__ import annotations

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from drawsmith import cli
from drawsmith.check import report
from drawsmith.check.expr import MeasureError, evaluate
from drawsmith.check.rules import RuleError, check, load_rules, parse_rule
from drawsmith.drawing import document, edit
from drawsmith.drawing.document import DrawingError
from drawsmith.geometry import measure2d


def sample_doc(view=None):
    """숨긴 gesture 레이어와 보이는 line 레이어. 기준점 4개, 선 3개."""
    doc = document.new_drawing(200, 200, layers=[("gesture", False), ("line", True)], view=view)
    edit.add_strokes(doc, [
        {"id": "gesture/spine/0", "layer": "gesture", "points": [[100, 20], [100, 180]], "width": 2},
        {"id": "line/box/0", "layer": "line", "points": [[0, 0], [10, 0], [10, 10], [0, 10]], "width": 1},
        {"id": "line/arm/0", "layer": "line", "points": [[0, 100], [30, 100], [30, 140]], "width": 1},
    ])
    for name, xy in {"a": [0, 0], "b": [30, 40], "c.left": [10, 0], "c.right": [0, 10]}.items():
        edit.set_landmark(doc, name, xy)
    return doc


def m(expr, doc=None):
    v, ev = evaluate(doc or sample_doc(), expr)
    return v.to_json(), ev.to_json()


def rule(rid="R-1", measure=None, expect=None, **extra):
    return {"format": "drawsmith.rule/1", "id": rid,
            "measure": measure or {"op": "distance", "from": "lm:a", "to": "lm:b"},
            "expect": expect or {"min": 40, "max": 60}, **extra}


class Measure2dTest(unittest.TestCase):
    def test_directions_and_angles(self):
        self.assertAlmostEqual(measure2d.direction_deg([0, 0], [10, 0]), 0)
        self.assertAlmostEqual(measure2d.direction_deg([0, 0], [0, -10]), 90)      # 화면 위
        self.assertAlmostEqual(measure2d.direction_deg([0, 0], [-10, 0]), 180)
        self.assertAlmostEqual(measure2d.interior_deg([10, 0], [0, 0], [0, 10]), 90)

    def test_offset(self):
        up = ([0, 0], [0, -10])                      # 화면 위로 향한 직선
        self.assertAlmostEqual(measure2d.offset([10, 0], *up), 10)      # 오른쪽 +
        self.assertAlmostEqual(measure2d.offset([-4, -7], *up), -4)
        self.assertAlmostEqual(measure2d.offset([3, 4], [0, 0], [10, 0]), 4)   # 오른쪽 직선이면 아래 +
        self.assertAlmostEqual(measure2d.offset([5, 5], [0, 0], [10, 10]), 0)
        with self.assertRaises(ValueError):
            measure2d.offset([1, 1], [2, 2], [2, 2])

    def test_overlap(self):
        sq = [[0, 0], [10, 0], [10, 10], [0, 10]]
        moved = lambda d: [[x + d, y] for x, y in sq]
        self.assertAlmostEqual(measure2d.overlap_area(sq, moved(5)), 50)
        self.assertAlmostEqual(measure2d.overlap_area(sq, moved(20)), 0)
        self.assertAlmostEqual(measure2d.overlap_area(sq, sq), 100)


class ExprTest(unittest.TestCase):
    def test_point_refs(self):
        self.assertEqual(m({"op": "point", "landmark": "b"})[0], [30.0, 40.0])
        self.assertEqual(m({"op": "point", "stroke": "line/arm/0", "at": "end"})[0], [30.0, 140.0])
        self.assertEqual(m({"op": "point", "stroke": "line/arm/0", "at": 0.5})[0], [30.0, 105.0])
        self.assertEqual(m({"op": "distance", "from": "stroke:line/arm/0:start", "to": [0, 140]})[0], 40.0)

    def test_numbers(self):
        self.assertEqual(m({"op": "distance", "from": "lm:a", "to": "lm:b"}), (50.0, {"landmarks": ["a", "b"], "strokes": []}))
        self.assertEqual(m({"op": "dx", "from": "lm:a", "to": "lm:b"})[0], 30.0)
        self.assertEqual(m({"op": "dy", "from": "lm:a", "to": "lm:b"})[0], 40.0)
        self.assertEqual(m({"op": "angle", "from": "lm:a", "to": "lm:c.left"})[0], 0.0)
        self.assertEqual(m({"op": "angle", "a": "lm:c.left", "at": "lm:a", "b": "lm:c.right"})[0], 90.0)
        self.assertEqual(m({"op": "offset", "point": "lm:c.left", "from": "lm:a", "to": "lm:c.right"})[0], -10.0)
        self.assertEqual(m({"op": "offset", "point": "lm:b", "from": "lm:a", "to": "lm:c.left"}),
                         (40.0, {"landmarks": ["a", "b", "c.left"], "strokes": []}))
        self.assertEqual(m({"op": "ratio", "a": {"op": "distance", "from": "lm:a", "to": "lm:b"}, "b": 20})[0], 2.5)

    def test_centroid_hull_contains_overlap_bbox_count(self):
        self.assertEqual(m({"op": "centroid", "of": "landmarks:c."})[0], [5.0, 5.0])
        self.assertEqual(m({"op": "centroid", "items": [{"at": "lm:a", "weight": 3},
                                                        {"at": [40, 0], "weight": 1}]})[0], [10.0, 0.0])
        box = {"op": "hull", "of": "stroke:line/box/0"}
        self.assertTrue(m({"op": "contains", "polygon": box, "points": [5, 5]})[0])
        self.assertFalse(m({"op": "contains", "polygon": box, "points": ["lm:b", [5, 5]]})[0])
        self.assertEqual(m({"op": "overlap", "a": box, "b": [[5, 0], [15, 0], [15, 10], [5, 10]]})[0], 50.0)
        self.assertEqual(m({"op": "bbox", "of": "stroke:line/arm/0", "get": "height"})[0], 40.0)
        self.assertEqual(m({"op": "bbox", "of": "layer:line"})[0], [0.0, 0.0, 30.0, 140.0])
        self.assertEqual(m({"op": "count", "layer": "line"})[0], 2)
        self.assertEqual(m({"op": "count", "strokes": "line/arm"})[0], 1)

    def test_hidden_layer_is_readable(self):
        v, ev = m({"op": "bbox", "of": "layer:gesture", "get": "height"})
        self.assertEqual((v, ev["strokes"]), (160.0, ["gesture/spine/0"]))

    def test_deterministic(self):
        expr = {"op": "angle", "a": "lm:b", "at": "lm:a", "b": "stroke:line/arm/0:end"}
        self.assertEqual(m(expr), m(expr))
        self.assertEqual(m({"op": "ratio", "a": 1, "b": 3})[0], 0.333333)

    def test_errors_have_where(self):
        cases = [
            ({"op": "nope"}, "op"),
            ({"op": "distance", "from": "lm:a"}, "to"),
            ({"op": "distance", "from": "lm:a", "to": "lm:zz"}, "to"),
            ({"op": "distance", "from": "lm:a", "to": "stroke:none:end"}, "to"),
            ({"op": "ratio", "a": 1, "b": {"op": "dx", "from": "lm:a", "to": "lm:c.right"}}, "b"),
            ({"op": "bbox", "of": "layer:none"}, "of"),
            ({"op": "bbox", "of": "layer:line", "get": "depth"}, "get"),
            ({"op": "hull", "of": "strokes:zz"}, "of"),
            ({"op": "point", "landmark": "a", "stroke": "line/arm/0"}, ""),
            ({"op": "distance", "from": "lm:a", "to": "lm:b", "extra": 1}, "extra"),
            ({"op": "offset", "point": "lm:b", "from": "lm:a"}, "to"),
            ({"op": "offset", "point": "lm:b", "from": "lm:a", "to": [0, 0]}, ""),
        ]
        for expr, where in cases:
            with self.subTest(expr=expr), self.assertRaises(MeasureError) as cm:
                evaluate(sample_doc(), expr)
            self.assertEqual(cm.exception.where, where)


class RuleTest(unittest.TestCase):
    def results(self, rules, doc=None, view=None):
        from drawsmith.check.rules import Rule
        res, warnings = check(doc or sample_doc(), [Rule(parse_rule(r), f"{r['id']}.json") for r in rules], view)
        return [r.status for r in res], res, warnings

    def test_pass_fail(self):
        statuses, res, _ = self.results([rule("R-1"), rule("R-2", expect={"max": 10})])
        self.assertEqual(statuses, ["pass", "fail"])
        self.assertEqual(res[0].to_json()["evidence"], {"landmarks": ["a", "b"], "strokes": []})
        self.assertEqual(report.label(res[0]), "R-1 통과 50 (40~60)")
        self.assertEqual(report.label(res[1]), "R-2 위반 50 (≤ 10)")
        self.assertEqual(report.summary(res), {"pass": 1, "fail": 1, "n/a": 0, "error": 0})

    def test_bool_expect(self):
        expr = {"op": "contains", "polygon": {"op": "hull", "of": "stroke:line/box/0"}, "points": [5, 5]}
        self.assertEqual(self.results([rule(measure=expr, expect={"is": True})])[0], ["pass"])
        self.assertEqual(self.results([rule(measure=expr, expect={"min": 1})])[0], ["error"])

    def test_views(self):
        r = rule(applies={"views": ["side_left"]})
        self.assertEqual(self.results([r])[0], ["error"])                                  # 시점 정보 없음
        self.assertEqual(self.results([r], sample_doc("side_left"))[0], ["pass"])
        self.assertEqual(self.results([r], sample_doc("front"))[0], ["n/a"])
        self.assertEqual(self.results([r], sample_doc("front"), view="side_left")[0], ["pass"])  # 덮어쓰기
        self.assertEqual(self.results([r], sample_doc("sideways"))[0], ["error"])               # 모르는 시점
        self.assertEqual(self.results([rule(applies={"views": ["any"]})])[0], ["pass"])

    def test_measure_error_is_status(self):
        statuses, res, _ = self.results([rule(measure={"op": "point", "landmark": "zz"})])
        self.assertEqual((statuses, res[0].where), (["error"], "measure.landmark"))
        statuses, res, _ = self.results([rule(measure={"op": "distance", "from": "lm:zz", "to": "lm:a"})])
        self.assertEqual((statuses, res[0].where), (["error"], "measure.from"))

    def test_cross_check_warning(self):
        _, _, warnings = self.results([rule("R-1", cross_check=["R-2", "R-9"]), rule("R-2")])
        self.assertEqual(warnings, ["R-1: 교차 검증 규칙을 함께 읽지 않았습니다: R-9"])

    def test_parse_errors_have_file_path(self):
        cases = [
            ({**rule(), "format": "x"}, "f.json:format"),
            ({**rule(), "extra": 1}, "f.json:extra"),
            ({k: v for k, v in rule().items() if k != "expect"}, "f.json:expect"),
            (rule(expect={"min": 5, "max": 1}), "f.json:expect"),
            (rule(applies={"views": ["sideways"]}), "f.json:applies.views[0]"),
        ]
        for obj, where in cases:
            with self.subTest(where=where), self.assertRaises(RuleError) as cm:
                parse_rule(obj, "f.json")
            self.assertTrue(cm.exception.where.startswith(where), cm.exception.where)

    def test_load_folder_sorted_and_duplicate_ids(self):
        with tempfile.TemporaryDirectory() as d:
            Path(d, "sub").mkdir()
            Path(d, "sub", "b.json").write_text(json.dumps(rule("R-2")))
            Path(d, "a.json").write_text(json.dumps(rule("R-1")))
            self.assertEqual([r.id for r in load_rules(d)], ["R-1", "R-2"])
            Path(d, "c.json").write_text(json.dumps(rule("R-1")))
            with self.assertRaises(RuleError) as cm:
                load_rules(d)
            self.assertTrue(cm.exception.where.endswith("c.json:id"))


class ViewKeyTest(unittest.TestCase):
    def test_view_round_trip_and_optional(self):
        doc = sample_doc("side_left")
        self.assertEqual(list(json.loads(document.dumps(doc)))[:3], ["format", "canvas", "view"])
        document.validate(sample_doc())                         # 없어도 됨
        doc["view"] = "Side"
        with self.assertRaises(DrawingError) as cm:
            document.validate(doc)
        self.assertEqual(cm.exception.where, "view")


class CliTest(unittest.TestCase):
    def run_cli(self, *argv):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = cli.main(list(argv))
        return code, out.getvalue(), err.getvalue()

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.d = Path(self.tmp.name)
        self.drawing = self.d / "x.drawing.json"
        document.save(sample_doc("front"), self.drawing)

    def tearDown(self):
        self.tmp.cleanup()

    def test_measure_inline_file_and_errors(self):
        expr = {"op": "distance", "from": "lm:a", "to": "lm:b"}
        code, out, _ = self.run_cli("measure", str(self.drawing), json.dumps(expr), "--json")
        self.assertEqual((code, json.loads(out)["value"], json.loads(out)["kind"]), (0, 50.0, "number"))
        p = self.d / "e.json"
        p.write_text(json.dumps(expr))
        self.assertEqual(json.loads(self.run_cli("measure", str(self.drawing), str(p), "--json")[1])["value"], 50.0)
        code, out, _ = self.run_cli("measure", str(self.drawing), '{"op": "distance", "from": "lm:a"}', "--json")
        self.assertEqual((code, json.loads(out)["where"]), (1, "to"))
        code, out, _ = self.run_cli("measure", str(self.drawing), "{bad", "--json")
        self.assertEqual(code, 1)

    def test_check_exit_codes(self):
        rules = self.d / "rules"
        rules.mkdir()
        (rules / "a.json").write_text(json.dumps(rule("R-1")))
        code, out, _ = self.run_cli("check", str(self.drawing), str(rules), "--json")
        res = json.loads(out)
        self.assertEqual((code, res["view"], res["summary"]["pass"]), (0, "front", 1))
        (rules / "b.json").write_text(json.dumps(rule("R-2", applies={"views": ["side_left"]})))
        self.assertEqual(self.run_cli("check", str(self.drawing), str(rules))[0], 0)          # n/a는 0
        self.assertEqual(self.run_cli("check", str(self.drawing), str(rules), "--view", "side_left")[0], 0)
        (rules / "c.json").write_text(json.dumps(rule("R-3", expect={"max": 1})))
        code, out, _ = self.run_cli("check", str(self.drawing), str(rules), "--json")
        self.assertEqual((code, json.loads(out)["summary"]["fail"]), (4, 1))
        (rules / "c.json").write_text(json.dumps(rule("R-3", measure={"op": "point", "landmark": "zz"})))
        self.assertEqual(self.run_cli("check", str(self.drawing), str(rules))[0], 4)          # error도 4

    def test_check_file_errors_exit_1(self):
        p = self.d / "bad.json"
        p.write_text(json.dumps({**rule(), "expect": {}}))
        code, out, _ = self.run_cli("check", str(self.drawing), str(p), "--json")
        self.assertEqual((code, json.loads(out)["where"]), (1, f"{p}:expect"))
        code, out, _ = self.run_cli("check", str(self.drawing), str(p), "--view", "sideways", "--json")
        self.assertEqual((code, json.loads(out)["where"]), (1, "--view"))

    def test_new_with_view(self):
        p = self.d / "n.drawing.json"
        self.assertEqual(self.run_cli("new", str(p), "--size", "10", "10", "--view", "side_left")[0], 0)
        self.assertEqual(document.load(p)["view"], "side_left")
        code, out, _ = self.run_cli("new", str(self.d / "m.json"), "--size", "10", "10", "--view", "Side", "--json")
        self.assertEqual((code, json.loads(out)["where"]), (1, "--view"))


if __name__ == "__main__":
    unittest.main()
