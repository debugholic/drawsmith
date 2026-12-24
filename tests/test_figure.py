"""인물 계산 명령: skeleton --fit, mass, curve, sheet, 측정식 bend·reversals·join (ARCHITECTURE.md D-17), 관절 이음 (D-21), 화풍 체형 변형 (D-20)."""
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
from drawsmith.figure import curves
from drawsmith.figure import mass as fm
from drawsmith.figure.outline import union_outline
from drawsmith.io import batch
from drawsmith.io import style as st

FIX = Path(__file__).parent / "fixtures"


def run(*argv):
    out = io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
        code = cli.main([str(a) for a in argv])
    return code, out.getvalue()


def circle(cx, cy, r, n=120):
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return np.stack([cx + r * np.cos(t), cy + r * np.sin(t)], 1)


def horseshoe(cx=200, cy=200, R=100, r=60, n=60):
    """위로 둥근 말굽 (화면 좌표, y 아래). 바깥 호 → 안쪽 호. 안쪽 호만 자르면 자체 감김이 부모와 반대."""
    t = np.linspace(0, np.pi, n)
    outer = np.stack([cx + R * np.cos(t), cy - R * np.sin(t)], 1)
    inner = np.stack([cx + r * np.cos(t[::-1]), cy - r * np.sin(t[::-1])], 1)
    return np.vstack([outer, inner])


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

    def test_corners_circle_none(self):
        self.assertEqual(cv.corners(circle(0, 0, 100), 15, closed=True), [])

    def test_corners_square(self):
        sq = np.array([[0, 0], [200, 0], [200, 200], [0, 200]], float)
        found = cv.corners(sq, 15, closed=True)
        self.assertEqual(len(found), 4)
        for q in found:   # 모서리 한 곳의 꺾임이 다시 뽑은 점 두 개에 나뉠 수 있다
            self.assertTrue(min(abs(q["x"]), abs(q["x"] - 200)) < 3 and min(abs(q["y"]), abs(q["y"] - 200)) < 3)
            self.assertGreaterEqual(q["deg"], 44)

    def test_corners_merge(self):
        Z = np.array([[0, 0], [100, 0], [110, 10], [200, 10]], float)
        self.assertEqual(len(cv.corners(Z, 15)), 1)               # 14px 떨어진 두 꺾임은 하나로
        self.assertEqual(len(cv.corners(Z, 15, merge_px=5)), 2)
        self.assertEqual(cv.corners(Z, 60), [])                   # 기준값은 부르는 쪽이 정한다

    def test_bridge_ends_on_line(self):
        S = cv.resample(np.array([[0, 0], [200, 0], [200, 200], [0, 200], [0, 0]], float), 3)
        B = cv.bridge(S, [200, 0], 30, 0.0)
        for end in (B[0], B[-1]):
            self.assertLess(cv.dist_to_poly(end, S), 1.0)
        self.assertLess(cv.bend(B, 165, 3)["corner_deg"], cv.bend(S, 165, 3)["corner_deg"])


    def test_piece_side_follows_parent(self):
        S = cv.resample(np.vstack([horseshoe(), horseshoe()[:1]]), 3)
        inner = cv.cut_open(S, [150, 200], [250, 200])
        self.assertNotEqual(cv.closed_side(inner), cv.closed_side(S))   # 자체 감김은 부모와 반대
        self.assertEqual(cv.piece_side(S, inner), cv.closed_side(S))
        self.assertEqual(cv.piece_side(S, inner[::-1]), -cv.closed_side(S))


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
        code, out = run("mass", self.body(), FIX / "stick.pose.json", spec, "--scale", 100,
                        "--fit", 400, 700, "-o", self.tmp / "polys2.json", "--corners", 15, "--json")
        self.assertEqual(code, 0, out)
        self.assertEqual(set(json.loads(out)["corners"]), set(ids))
        self.assertEqual(polys.read_text(), (self.tmp / "polys2.json").read_text())   # 표시만, 결과는 그대로
        cs = [q for qs in json.loads(out)["corners"].values() for q in qs]
        self.assertTrue(cs and all(set(q["near"]) == {"name", "px"} for q in cs))
        spec2 = write(self.tmp / "m2.json", {**json.loads(Path(spec).read_text()), "marks": {"here": [0, 3, 0]}})
        code, out = run("mass", self.body(), FIX / "stick.pose.json", spec2, "--scale", 100,
                        "--fit", 400, 700, "-o", self.tmp / "polys3.json", "--corners", 15, "--json")
        self.assertEqual(code, 0, out)
        names = {q["near"]["name"] for qs in json.loads(out)["corners"].values() for q in qs}
        self.assertTrue(names)   # 관절 이름 또는 marks 이름
        d = self.tmp / "lm.drawing.json"
        run("new", d, "--size", 400, 700)
        code, out = run("mass", self.body(), FIX / "stick.pose.json", spec2, "--scale", 100,
                        "--fit", 400, 700, "-o", self.tmp / "polys4.json", "--landmarks", d, "--json")
        self.assertEqual(code, 0, out)
        lms = json.loads(d.read_text())["landmarks"]
        self.assertIn("here", lms)                                     # marks
        self.assertIn("root", lms)                                     # 관절
        self.assertEqual(sorted(json.loads(out)["landmarks"]), sorted(lms))
        self.assertEqual((self.tmp / "polys4.json").read_text(), (self.tmp / "polys3.json").read_text())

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
        self.assertNotIn("corners", rep["line/back"])
        code, out = run("curve", curves, "-o", self.tmp / "s2.json", "--corners", 15, "--json")
        self.assertEqual(code, 0, out)
        rep2 = {r["id"]: r for r in json.loads(out)["report"]}
        self.assertIsInstance(rep2["line/back"]["corners"], list)
        self.assertEqual(strokes.read_text(), (self.tmp / "s2.json").read_text())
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
        code, out = run("sheet", d, "-o", self.tmp / "marks.png", "--marks", 15, "--json")
        self.assertEqual(code, 0, out)

        doc = document.load(d)
        doc2, res = batch.apply_commands(doc, [{"op": "curves.add", "spec": str(curves)}])
        self.assertEqual(len(doc2["strokes"]), 4)

    def test_light_on_cut_piece_uses_parent_side(self):
        S = cv.resample(np.vstack([horseshoe(), horseshoe()[:1]]), 3)[:-1]
        write(self.tmp / "p.json", {"format": "drawsmith.polygons/1",
                                    "polygons": [{"id": "shoe", "points": S.round(2).tolist()}]})
        c = write(self.tmp / "c.json", {"format": "drawsmith.curves/1", "lines": {"shoe": "p.json#shoe"}, "curves": [
            {"id": "inner", "line": "shoe", "cut": [[150, 200], [250, 200]],
             "light": {"from": [0, -1], "width": [1, 3]}}]})
        code, out = run("curve", c, "-o", self.tmp / "s.json")
        self.assertEqual(code, 0, out)
        (s,) = json.loads((self.tmp / "s.json").read_text())
        # 빛은 위에서. 안쪽 호 꼭대기의 바깥(빈 곳)은 아래쪽이라 그늘, 굵어야 한다 (자체 감김으로 정하면 1.0)
        self.assertGreater(s["width"][len(s["width"]) // 2], 2.5)

    def test_curve_tries(self):
        S = cv.resample(np.vstack([horseshoe(), horseshoe()[:1]]), 3)[:-1]
        write(self.tmp / "p.json", {"format": "drawsmith.polygons/1",
                                    "polygons": [{"id": "shoe", "points": S.round(2).tolist()}]})
        plan = {"format": "drawsmith.curves/1", "lines": {"shoe": "p.json#shoe"}, "curves": [
            {"id": "c", "bridge": {"on": "shoe", "near": [300, 200], "half": 20, "bulge": 0}, "emit": False,
             "try": {"near": [[300, 200], [296, 190]], "half": [20, 30], "bulge": [0, 0.1]}},
            {"id": "fixed", "splice": {"on": "shoe", "with": ["c"]}}]}
        c = write(self.tmp / "c.json", plan)
        code, out = run("curve", c, "-o", self.tmp / "s0.json", "--json")   # 플래그가 없으면 try 무시
        self.assertEqual(code, 0, out)
        self.assertEqual([r["id"] for r in json.loads(out)["report"]], ["c", "fixed"])
        code, out = run("curve", c, "-o", self.tmp / "s.json", "--tries", "--corners", 15, "--json")
        self.assertEqual(code, 0, out)
        rep = json.loads(out)["report"]
        ids = [r["id"] for r in rep]
        self.assertEqual(len(ids), 8 + 2)
        self.assertEqual(ids[0], "explore/c/n300,200_h20_b0")
        self.assertEqual(ids[-2:], ["c", "fixed"])   # 원래 항목은 그대로, 탐색 선은 바로 앞
        self.assertTrue(all("join_deg" in r and "corners" in r for r in rep[:8]))
        S2 = json.loads((self.tmp / "s.json").read_text())
        self.assertEqual(S2[-1], json.loads((self.tmp / "s0.json").read_text())[-1])   # 최종 선은 같음
        e = next(s for s in S2 if s["id"] == "explore/c/n296,190_h30_b0.1")
        self.assertEqual(e["layer"], "explore")
        self.assertEqual(e["source"]["try"], {"near": [296, 190], "half": 30, "bulge": 0.1})
        self.assertEqual(json.loads(out)["warnings"], ["bans가 없어 탐색 선이 금지를 통과했는지 보지 않았습니다."])
        code, out = run("curve", write(self.tmp / "c2.json", {**plan, "bans": {"join_deg": 0}}), "--tries", "--json")
        self.assertEqual(code, 0, out)
        (w,) = json.loads(out)["warnings"]
        self.assertIn("c: 탐색 선 8개 중 금지를 통과한 것이 없습니다", w)
        code, out = run("curve", write(self.tmp / "c3.json", {**plan, "bans": {"join_deg": 360}}), "--tries", "--json")
        self.assertEqual(json.loads(out)["warnings"], [])
        code, out = run("curve", write(self.tmp / "c4.json", {**plan, "bans": {"width": 1}}), "--tries")
        self.assertEqual(code, 1, out)
        self.assertIn("모르는 키", out)
        for bad, where in (({"id": "x", "chain": [[0, 0], [9, 9]], "try": {"half": [1]}}, "bridge 항목"),
                           ({**plan["curves"][0], "try": {"width": [1]}}, "모르는 키"),
                           ({**plan["curves"][0], "try": {"half": []}}, "비어 있지")):
            code, out = run("curve", write(self.tmp / "b.json", {**plan, "curves": [bad]}), "--tries")
            self.assertEqual(code, 1, out)
            self.assertIn(where, out)

    def test_light_on_concave_open_line_uses_closed_line(self):
        """안쪽으로 휜 chain·bridge도 닿는 닫힌 선 기준으로 바깥을 정한다 (t50). 전에는 선 자체 감김으로 거꾸로 잡혔다."""
        for rev in (False, True):
            C = circle(200, 200, 100)[::-1 if rev else 1]
            write(self.tmp / "pc.json", {"format": "drawsmith.polygons/1",
                                          "polygons": [{"id": "body", "points": C.round(2).tolist()}]})
            items = {"chain": {"chain": [{"on": "body", "near": [110, 150]}, [135, 200], {"on": "body", "near": [110, 250]}]},
                     "bridge": {"bridge": {"on": "body", "near": [100, 200], "half": 40, "bulge": -0.3}}}
            for name, item in items.items():
                mean = {}
                for key, fr in (("lit", [-1, 0]), ("shade", [1, 0])):
                    plan = write(self.tmp / "cc.json", {"format": "drawsmith.curves/1", "scale": 100,
                                                         "lines": {"body": "pc.json#body"},
                                                         "curves": [{"id": "line/a", **item, "light": {"from": fr}}]})
                    code, out = run("curve", plan, "-o", self.tmp / "cs.json")
                    self.assertEqual(code, 0, out)
                    mean[key] = float(np.mean(json.loads((self.tmp / "cs.json").read_text())[0]["width"]))
                self.assertLess(mean["lit"], mean["shade"], (name, rev))

    def test_side_near(self):
        C = circle(200, 200, 100)
        a = np.radians(np.linspace(150, 210, 41))
        depth = 25 * np.sin(np.linspace(0, np.pi, 41))   # 원 안쪽으로 휜 선, 양 끝은 원 위
        concave = np.stack([200 + (100 - depth) * np.cos(a), 200 + (100 - depth) * np.sin(a)], 1)
        self.assertEqual(cv.side_near(C, concave), cv.side_near(C[::-1], concave))
        self.assertEqual(cv.side_near(C, concave), -cv.side_near(C, concave[::-1]))
        self.assertIsNone(cv.side_near(C, np.array([[190, 200], [210, 200]], float)))   # 깊숙한 안쪽: 정할 수 없음

    def test_bad_light(self):
        c = write(self.tmp / "c.json", {"format": "drawsmith.curves/1", "curves": [
            {"id": "a", "chain": [[0, 0], [10, 5], [20, 0]], "light": {"from": [0, 0]}}]})
        code, out = run("curve", c)
        self.assertEqual(code, 1)
        self.assertIn("light.from", out)

    def test_mass_override(self):
        spec = write(self.tmp / "mo.json", {
            "format": "drawsmith.masses/1",
            "masses": [{"name": "leg", "axis": ["leg.{side}.a", "leg.{side}.c"], "front": [0, 0, 1],
                        "out": [1, 0, 0], "section": "limb"}]})
        before = Path(spec).read_text()
        args = ("mass", self.body(), FIX / "stick.pose.json", spec, "--scale", 100, "--fit", 400, 700)
        code, out = run(*args, "-o", self.tmp / "a.json", "--json")
        self.assertEqual(code, 0, out)
        code, out = run(*args, "-o", self.tmp / "b.json", "--section-mul", "leg", "out", 2, "--json")
        self.assertEqual(code, 0, out)
        width = lambda f: (lambda p: max(x for x, _ in p) - min(x for x, _ in p))(
            json.loads((self.tmp / f).read_text())["polygons"][0]["points"])
        self.assertGreater(width("b.json"), width("a.json"))
        code, out = run(*args, "-o", self.tmp / "c.json", "--set", "leg.section", "[[0,0.1,0.1,0.1,0.1],[1,0.1,0.1,0.1,0.1]]",
                        "--json")
        self.assertEqual(code, 0, out)
        self.assertEqual(Path(spec).read_text(), before)   # 파일은 그대로
        for bad in (("--set", "nope.section", "1"), ("--set", "leg.section", "{x"), ("--section-mul", "leg", "up", "2")):
            code, _ = run(*args, "-o", self.tmp / "d.json", *bad)
            self.assertEqual(code, 1)

    def test_bad_mass_spec(self):
        spec = write(self.tmp / "m.json", {"format": "drawsmith.masses/1",
                                            "masses": [{"name": "x", "axis": ["nope", "top"], "front": [0, 0, 1],
                                                        "out": [1, 0, 0], "section": "limb"}]})
        code, _ = run("mass", self.body(), FIX / "stick.pose.json", spec, "-o", self.tmp / "o.json")
        self.assertEqual(code, 1)


    def test_curve_ends(self):
        # 긴 가로선 끝에 짧은 갈고리: 가운데는 곧고 꺾임은 끝에서 6px 안에만 있다
        hook = cv.resample(np.array([[0, 0], [200, 0], [204, 6]], float), 3)
        box = np.array([[190, -20], [260, -20], [260, 40], [190, 40]], float)
        write(self.tmp / "p.json", {"format": "drawsmith.polygons/1", "polygons": [
            {"id": "box", "points": box.tolist()}]})
        item = {"id": "h", "chain": hook.round(2).tolist(), "step": 3}
        plan = {"format": "drawsmith.curves/1", "lines": {"box": "p.json#box"}, "curves": [item]}
        code, out = run("curve", write(self.tmp / "c0.json", plan), "--corners", 15, "--json")
        self.assertEqual(code, 0, out)
        (r0,) = json.loads(out)["report"]
        self.assertGreater(r0["corner_deg"], 30)
        self.assertNotIn("ends", r0)
        self.assertTrue(all(q["from_end"] < 15 for q in r0["corners"]))   # 꺾인 자리가 끝 가까이라는 것이 보인다

        plan["curves"] = [{**item, "ends": ["open", {"type": "T", "on": "box"}], "end_px": 15}]
        code, out = run("curve", write(self.tmp / "c1.json", plan), "--json")
        self.assertEqual(code, 0, out)
        (r,) = json.loads(out)["report"]
        self.assertEqual(r["ends"], ["open", "T"])
        self.assertLess(r["corner_deg"], 5)                     # 끝 구간은 가운데 꺾임으로 세지 않는다
        self.assertLess(r["end_corner_deg"][0], 1)              # open 끝도 끝 구간으로 따로 잰다
        self.assertGreater(r["end_corner_deg"][1], 30)          # 대신 끝 꺾임으로 따로 나온다
        self.assertIsNone(r["end_gap_px"][0])
        self.assertGreater(r["end_gap_px"][1], 10)              # 상자 안쪽에 떨어져 끝남: 선에 닿지 않음
        self.assertEqual(r["end_inside"], [None, True])
        self.assertNotIn("join_deg", r)

        bans = {"end_gap_px": 2}
        plan["bans"] = bans
        plan["curves"] = [{"id": "s", "line": "box", "cut": [[190, -20], [260, 40]], "emit": False}]
        self.assertTrue(curves.passes({"end_gap_px": [None, 1.0], "join_deg": [None]}, bans))
        self.assertFalse(curves.passes({"end_gap_px": [None, 3.0]}, bans))

        for bad, where in (({**item, "ends": ["T"]}, "두 개"),
                           ({**item, "ends": ["T", "bend"], "end_px": 9}, "끝은"),
                           ({**item, "ends": ["T", "join"]}, "end_px"),
                           ({**item, "ends": [{"type": "open", "on": "box"}, "join"], "end_px": 9}, "open 끝"),
                           ({**item, "end_px": 9}, "ends가 있을 때만"),
                           ({"id": "b", "line": "box", "ends": ["T", "T"], "end_px": 9}, "열린 선 전용")):
            code, out = run("curve", write(self.tmp / "b.json", {**plan, "curves": [bad]}))
            self.assertEqual(code, 1, out)
            self.assertIn(where, out)

    def test_curve_tries_on_line(self):
        S = cv.resample(np.vstack([horseshoe(), horseshoe()[:1]]), 3)[:-1]
        write(self.tmp / "p.json", {"format": "drawsmith.polygons/1",
                                    "polygons": [{"id": "shoe", "points": S.round(2).tolist()}]})
        plan = {"format": "drawsmith.curves/1", "lines": {"shoe": "p.json#shoe"}, "curves": [
            {"id": "piece", "line": "shoe", "cut": [[100, 200], [300, 200]], "longer": True,
             "try": {"from": [[100, 200], [110, 190]], "fair": [1, 3]}}]}
        code, out = run("curve", write(self.tmp / "c.json", plan), "--tries", "--json")
        self.assertEqual(code, 0, out)
        rep = json.loads(out)["report"]
        self.assertEqual([r["id"] for r in rep], ["explore/piece/a100,200_f1", "explore/piece/a100,200_f3",
                                                   "explore/piece/a110,190_f1", "explore/piece/a110,190_f3",
                                                   "piece"])
        self.assertTrue(all("fair_shift" in r for r in rep[:4]))
        self.assertNotIn("fair_shift", rep[-1])
        for bad, where in (({"id": "x", "line": "shoe", "try": {"from": [[0, 0]]}}, "cut이 있는"),
                           ({**plan["curves"][0], "try": {"half": [1]}}, "line 항목에 가능"),
                           ({"id": "x", "chain": [[0, 0], [9, 9]], "try": {"fair": [1]}}, "bridge 항목이나 line")):
            code, out = run("curve", write(self.tmp / "b.json", {**plan, "curves": [bad]}), "--tries")
            self.assertEqual(code, 1, out)
            self.assertIn(where, out)


def _arm(deg):
    a = np.radians(deg)
    return {"shoulder": np.array([0, 1.0, 0]), "elbow": np.zeros(3),
            "wrist": np.array([np.sin(a), -np.cos(a), 0]) * 0.9}


def _px(X):
    return np.asarray(X)[..., :2] * np.array([200, -200]) + np.array([300, 300])


def _arm_spec(joint=None):
    m = [{"name": "upper", "axis": ["shoulder", "elbow"], "front": [1, 0, 0], "out": [0, 0, 1],
          "section": [[0, .1, .1, .1, .1], [1, .08, .08, .08, .08]]},
         {"name": "fore", "axis": ["elbow", "wrist"], "front": [0, 0, 1], "out": [1, 0, 0],
          "section": [[0, .08, .08, .08, .08], [1, .06, .06, .06, .06]]}]
    if joint is not None:
        m.append({"name": "ej", "joint": {"from": "upper", "to": "fore", **joint}})
    return {"format": "drawsmith.masses/1", "masses": m, "groups": {"arm": [x["name"] for x in m]}}


def _inside(p, P):
    x, y = p
    hit = False
    for (x1, y1), (x2, y2) in zip(P, np.roll(P, -1, 0)):
        if (y1 > y) != (y2 > y) and x < x1 + (y - y1) * (x2 - x1) / (y2 - y1):
            hit = not hit
    return hit


def _reach(P, deg, toward=None):
    """팔꿈치 픽셀에서 편 쪽(굽힘 바깥 이등분) 또는 toward 방향으로 바깥선까지 거리."""
    a = np.radians(deg)
    if toward is None:
        ta, tb = np.array([0, -1.0]), np.array([np.sin(a), -np.cos(a)])
        toward = -(tb - ta) / np.linalg.norm(tb - ta)
    v = np.asarray(toward, float) * np.array([1, -1])
    c, t = _px(np.zeros(3)), 0.0
    while _inside(c + v * t, P):
        t += 0.25
    return t


class JointTest(unittest.TestCase):
    """관절 이음 덩어리 (D-21). 모양 값은 시험용이고 도구 기본값이 아니다."""

    def test_joint_fills_notch_on_stretch_side(self):
        for deg in (90, 140):
            bare = fm.build(_arm_spec(), _arm(deg), {}, _px)["arm"]
            joined = fm.build(_arm_spec({}), _arm(deg), {}, _px)["arm"]
            self.assertLess(_reach(bare, deg), 3)          # 두 관만: 편 쪽이 팔꿈치 중심까지 파임
            self.assertGreater(_reach(joined, deg), 15)    # 이음: 고리 반지름(0.08~0.1 × 200px)만큼 메움

    def test_bend_reported(self):
        for deg in (0, 90, 140):
            info = {}
            fm.build(_arm_spec({}), _arm(deg), {}, _px, info=info)
            self.assertAlmostEqual(info["joints"]["ej"]["bend_deg"], deg, delta=0.5)

    def test_stretch_by_bend_table(self):
        base = _reach(fm.build(_arm_spec({}), _arm(90), {}, _px)["arm"], 90)
        st = {"stretch": [[0, 0], [90, 0.05], [140, 0.05]]}
        more = _reach(fm.build(_arm_spec(st), _arm(90), {}, _px)["arm"], 90)
        self.assertGreater(more, base + 6)                 # 0.05 × 200px = 10px 근처
        info = {}
        straight = fm.build(_arm_spec(st), _arm(0), {}, _px, info=info)["arm"]
        plain = fm.build(_arm_spec({}), _arm(0), {}, _px)["arm"]
        self.assertTrue(np.allclose(straight, plain))      # 표 값 0°에서 0 → 폄에서는 그대로

    def test_fold_pushes_inner_side(self):
        deg = 90
        a, b = (fm.build(_arm_spec(j), _arm(deg), {}, _px)["arm"] for j in ({}, {"fold": 0.1}))
        inner = np.array([1.0, 1.0]) / np.sqrt(2)   # 굽힌 쪽 이등분 (안쪽: 어깨 쪽 +y와 손목 쪽 +x 사이)
        self.assertGreater(abs(float(np.sum(b[:, 0] * np.roll(b[:, 1], -1) - np.roll(b[:, 0], -1) * b[:, 1]))),
                           abs(float(np.sum(a[:, 0] * np.roll(a[:, 1], -1) - np.roll(a[:, 0], -1) * a[:, 1]))))
        self.assertGreater(_reach(b, deg, inner), _reach(a, deg, inner))

    def test_bone_bump(self):
        j = {"bones": [{"dir": [-1, 0, 0], "dist": 0.08, "radius": 0.04}]}
        a = fm.build(_arm_spec({}), _arm(0), {}, _px)["arm"]
        b = fm.build(_arm_spec(j), _arm(0), {}, _px)["arm"]
        self.assertGreater(_reach(b, 0, [-1, 0]), _reach(a, 0, [-1, 0]) + 3)   # 뒤쪽으로 돌기
        self.assertAlmostEqual(_reach(b, 0, [1, 0]), _reach(a, 0, [1, 0]), delta=1)

    def test_deterministic(self):
        j = {"stretch": 0.02, "fold": 0.01, "bones": [{"dir": [-1, 0, 0], "dist": 0.07, "radius": 0.03}]}
        x = fm.build(_arm_spec(j), _arm(120), {}, _px)["arm"]
        y = fm.build(_arm_spec(j), _arm(120), {}, _px)["arm"]
        self.assertTrue(np.array_equal(x, y))

    def test_errors(self):
        bad = [({"from": "nope"}, "joint.from"), ({"rings": 1}, "rings"), ({"stretch": [[90, 1], [0, 0]]}, "stretch"),
               ({"stretch": True}, "stretch"), ({"bones": [{"dir": [0, -1, 0], "dist": 0.1, "radius": 0.02}]}, "dir"),
               ({"bones": [{"dir": [-1, 0, 0], "dist": 0.1}]}, "bones[0]"),
               ({"bones": [{"dir": [-1, 0, 0], "dist": 0.1, "radius": 0}]}, "radius")]
        for joint, where in bad:
            spec = _arm_spec({k: v for k, v in joint.items() if k != "from"})
            if "from" in joint:
                spec["masses"][-1]["joint"]["from"] = joint["from"]
            with self.assertRaises(fm.MassError, msg=joint) as cm:
                fm.build(spec, _arm(0), {}, _px)
            self.assertIn(where, cm.exception.where)
        late = _arm_spec({})
        late["masses"].insert(0, late["masses"].pop())   # joint가 관보다 앞
        with self.assertRaises(fm.MassError):
            fm.build(late, _arm(90), {}, _px)

    def test_cli_reports_joints(self):
        tmp = Path(tempfile.mkdtemp())
        body = write(tmp / "b.json", {"skeleton": json.loads((FIX / "stick.skeleton.json").read_text()),
                                      "sections": {"limb": [[0, .1, .1, .1, .1], [1, .06, .06, .06, .06]]}})
        spec = write(tmp / "m.json", {"format": "drawsmith.masses/1", "masses": [
            {"name": "up", "axis": ["arm.{side}.a", "arm.{side}.b"], "front": [0, 0, 1], "out": [1, 0, 0], "section": "limb"},
            {"name": "lo", "axis": ["arm.{side}.b", "arm.{side}.c"], "front": [0, 0, 1], "out": [1, 0, 0], "section": "limb"},
            {"name": "el", "joint": {"from": "up", "to": "lo", "stretch": 0.01}}]})
        code, out = run("mass", body, FIX / "stick.pose.json", spec, "--scale", 100, "--fit", 400, 700,
                        "-o", tmp / "p.json", "--json")
        self.assertEqual(code, 0, out)
        self.assertAlmostEqual(json.loads(out)["joints"]["el"]["bend_deg"], 40, delta=1)
        self.assertEqual([p["id"] for p in json.loads((tmp / "p.json").read_text())["polygons"]], ["up", "lo", "el"])


class EditorPoseTest(unittest.TestCase):
    """곧게 편 팔다리를 손·발 목표로 바꿔도 뿌리 관절이 돌아가지 않음."""

    def test_straight_limb_keeps_root_rotation(self):
        from drawsmith.figure.figure import editor_pose
        from drawsmith.skeleton.schema import parse_pose, parse_skeleton
        from drawsmith.skeleton.solve import solve
        sk = parse_skeleton(json.loads((FIX / "stick.skeleton.json").read_text()))
        for twist in (0, 35):
            for bend in (0, 0.2, 40):
                src = {"format": "drawsmith.pose/1", "rotations": {"arm.left.a": {"flex": 20, "abduct": 10, "twist": twist}, "arm.left.b": {"flex": bend}}}
                a = solve(sk, parse_pose(src, sk))
                b = solve(sk, parse_pose(editor_pose(src, sk), sk))
                r, m, _ = sk.chains["arm.left"]
                for i in (r, m):
                    turn = np.degrees(np.arccos(np.clip((np.trace(a.rotations[i].T @ b.rotations[i]) - 1) / 2, -1, 1)))
                    self.assertLess(turn, 4, (twist, bend, i))   # 곧은 팔은 풀이가 2도쯤 굽혀 둠


class TurnTest(unittest.TestCase):
    """mass 식 turn: 기준 자세 방향을 관절 월드 회전으로 돌림."""

    def _solved(self, flex):
        from drawsmith.skeleton.schema import parse_pose, parse_skeleton
        from drawsmith.skeleton.solve import solve
        sk = parse_skeleton(json.loads((FIX / "stick.skeleton.json").read_text()))
        pose = json.loads((FIX / "stick.pose.json").read_text())
        pose["overrides"] = {"arm.left.b": {"flex": flex}}
        sv = solve(sk, parse_pose(pose, sk))
        return ({n: sv.positions[i] for i, n in enumerate(sk.names)},
                {n: sv.rotations[i] for i, n in enumerate(sk.names)})

    def test_front_stays_perpendicular_at_any_bend(self):
        for flex in (0, 45, 90, 135):
            P, R = self._solved(flex)
            ev = fm.Evaluator(P, {}, "left", R)
            f = ev({"turn": ["arm.{side}.b", [0, 0, 1]]})
            d = P["arm.left.c"] - P["arm.left.b"]
            self.assertAlmostEqual(float(np.linalg.norm(f)), 1.0, places=6)
            self.assertLess(abs(float(f @ d)) / float(np.linalg.norm(d)), 1e-6, flex)
            self.assertTrue(np.allclose(f, R["arm.left.b"] @ [0, 0, 1]))

    def test_errors(self):
        P, R = self._solved(30)
        for e, where in (({"turn": ["nope", [0, 0, 1]]}, "turn[0]"), ({"turn": ["arm.left.b"]}, "turn"),
                         ({"turn": ["arm.left.b", 2]}, "turn[1]")):
            with self.assertRaises(fm.MassError) as cm:
                fm.Evaluator(P, {}, "left", R)(e, "x")
            self.assertIn(where, cm.exception.where)
        with self.assertRaises(fm.MassError):          # 회전을 안 넘기면 쓸 수 없음
            fm.Evaluator(P, {}, "left")({"turn": ["arm.left.b", [0, 0, 1]]})

    def test_side_pick(self):
        P, R = self._solved(0)
        e = {"side": [[1, 0, 0], [-1, 0, 0]]}
        self.assertEqual(fm.Evaluator(P, {}, "left", R)(e).tolist(), [1, 0, 0])
        self.assertEqual(fm.Evaluator(P, {}, "right", R)(e).tolist(), [-1, 0, 0])
        for bad, side in (({"side": [[1, 0, 0]]}, "left"), (e, "both")):
            with self.assertRaises(fm.MassError):
                fm.Evaluator(P, {}, side, R)(bad, "x")

    def test_cli_uses_turn(self):
        tmp = Path(tempfile.mkdtemp())
        body = write(tmp / "b.json", {"skeleton": json.loads((FIX / "stick.skeleton.json").read_text()),
                                      "sections": {"limb": [[0, .1, .1, .1, .1], [1, .06, .06, .06, .06]]}})
        spec = write(tmp / "m.json", {"format": "drawsmith.masses/1", "masses": [
            {"name": "lo", "axis": ["arm.{side}.b", "arm.{side}.c"], "front": {"turn": ["arm.{side}.b", [0, 0, 1]]},
             "out": [1, 0, 0], "section": "limb"}]})
        code, out = run("mass", body, FIX / "stick.pose.json", spec, "--scale", 100, "--fit", 400, 700,
                        "-o", tmp / "p.json", "--json")
        self.assertEqual(code, 0, out)


class BothSidesTest(unittest.TestCase):
    """mass --side both: 두 쪽 덩어리와 합친 그룹."""

    def test_both(self):
        P = {"top": np.array([0, 1.0, 0]), "bot": np.zeros(3),
             "hand.left": np.array([0.3, 1.0, 0]), "hand.right": np.array([-0.3, 1.0, 0])}
        sec = [[0, .1, .1, .1, .1], [1, .1, .1, .1, .1]]
        spec = {"format": "drawsmith.masses/1", "masses": [
            {"name": "trunk", "axis": ["bot", "top"], "front": [0, 0, 1], "out": [1, 0, 0], "section": sec},
            {"name": "arm", "axis": ["top", "hand.{side}"], "front": [0, 0, 1], "out": [0, 1, 0], "section": sec}],
            "groups": {"body": ["trunk", "arm"]}}
        out = fm.build(spec, P, {}, _px, side="both")
        self.assertTrue({"arm.left", "arm.right", "body.left", "body.right", "body"} <= set(out))
        w = lambda k: float(np.ptp(out[k][:, 0]))
        self.assertGreater(w("body"), w("body.left") + 30)          # 두 팔을 다 품은 바깥선
        self.assertAlmostEqual(w("body.left"), w("body.right"), delta=2)
        self.assertTrue(np.array_equal(out["body"], fm.build(spec, P, {}, _px, side="both")["body"]))


class BlendTest(unittest.TestCase):
    """그룹 blend (매끈한 합침)와 관 caps (D-23). 반지름 값은 시험용이다."""

    def setUp(self):
        self.P = {"a0": np.array([0, 0, 0.0]), "a1": np.array([0, 1.0, 0]), "b1": np.array([1.0, 1.0, 0]),
                  "c0": np.array([2.0, 0, 0]), "c1": np.array([2.0, 1.0, 0])}
        sec = [[0, .1, .1, .1, .1], [1, .1, .1, .1, .1]]
        self.spec = {"format": "drawsmith.masses/1", "masses": [
            {"name": "up", "axis": ["a0", "a1"], "front": [0, 0, 1], "out": [1, 0, 0], "section": sec},
            {"name": "side", "axis": ["a1", "b1"], "front": [0, 0, 1], "out": [0, 1, 0], "section": sec},
            {"name": "far", "axis": ["c0", "c1"], "front": [0, 0, 1], "out": [1, 0, 0], "section": sec}],
            "groups": {"plain": ["up", "side"],
                       "soft": {"members": ["up", "side"], "blend": {"r": 0.2, "pairs": [["up", "side"]]}}}}

    def area(self, poly):
        x, y = poly[:, 0], poly[:, 1]
        return 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))

    def test_blend_fills_inner_corner_only(self):
        info: dict = {}
        out = fm.build(self.spec, self.P, {}, _px, info=info, scale=100)
        self.assertGreater(info["blend"]["soft"], 50)                    # 안쪽 모서리를 메움
        self.assertGreater(self.area(out["soft"]), self.area(out["plain"]) + 50)
        # 안쪽 모서리(관 둘 다 가까운 곳)는 메워지고, 관 하나의 바깥 둘레는 그대로
        inner = np.array(_px(np.array([0.13, 0.87, 0])))
        d = lambda k: float(np.min(np.linalg.norm(out[k] - inner, axis=1)))
        self.assertLess(d("soft"), d("plain") - 3)
        tip = np.array(_px(np.array([0, 0, 0.0])))
        e = lambda k: float(np.min(np.linalg.norm(out[k] - tip, axis=1)))
        self.assertAlmostEqual(e("soft"), e("plain"), delta=1.5)

    def test_far_pair_fills_nothing_and_errors(self):
        spec = json.loads(json.dumps(self.spec))
        spec["groups"]["gap"] = {"members": ["up", "far"], "blend": {"r": 0.2, "pairs": [["up", "far"]]}}
        info: dict = {}
        fm.build(spec, self.P, {}, _px, info=info, scale=100)
        self.assertEqual(info["blend"]["gap"], 0)                         # r보다 멀면 안 메움
        with self.assertRaises(fm.MassError):
            fm.build(self.spec, self.P, {}, _px)                          # scale 없음
        bad = [({"members": ["up", "side"], "blend": {"r": 0.2, "pairs": [["up", "far"]]}}, "pairs"),
               ({"members": ["up", "side"], "blend": {"r": -1, "pairs": [["up", "side"]]}}, "blend"),
               ({"members": ["up", "side"], "blend": {"r": 0.2, "pairs": [["up"]]}}, "pairs"),
               ({"items": ["up"]}, "groups.x")]
        for g, where in bad:
            spec = json.loads(json.dumps(self.spec))
            spec["groups"]["x"] = g
            with self.assertRaises(fm.MassError, msg=g) as cm:
                fm.build(spec, self.P, {}, _px, scale=100)
            self.assertIn(where, cm.exception.where)

    def test_both_sides_suffix(self):
        P = dict(self.P, **{"a1": np.array([0, 1.0, 0])})
        P["b1.left"], P["b1.right"] = np.array([1.0, 1.0, 0]), np.array([-1.0, 1.0, 0])
        spec = json.loads(json.dumps(self.spec))
        spec["masses"][1]["axis"] = ["a1", "b1.{side}"]
        info: dict = {}
        out = fm.build(spec, P, {}, _px, side="both", info=info, scale=100)
        self.assertGreater(info["blend"]["soft.left"], 50)
        self.assertGreaterEqual(info["blend"]["soft"], info["blend"]["soft.left"])   # 두 쪽 쌍을 모두 씀 (메움이 겹칠 수 있음)
        self.assertGreater(info["blend"]["soft.right"], 50)
        self.assertIn("soft", out)

    def test_caps_round_end(self):
        spec = json.loads(json.dumps(self.spec))
        flat = fm.build(spec, self.P, {}, _px, scale=100)["far"]
        spec["masses"][2]["caps"] = [0, 1]
        dome = fm.build(spec, self.P, {}, _px, scale=100)["far"]
        top = lambda o: float(o[:, 1].min())                              # 화면 y가 작을수록 위
        self.assertLess(top(dome), top(flat) - 5)                         # 끝(c1) 쪽으로 돔이 나옴
        self.assertAlmostEqual(float(flat[:, 1].max()), float(dome[:, 1].max()), delta=1.5)   # 시작은 그대로
        spec["masses"][2]["caps"] = [0, -1]
        with self.assertRaises(fm.MassError) as cm:
            fm.build(spec, self.P, {}, _px, scale=100)
        self.assertIn("caps", cm.exception.where)


class TemplateTest(unittest.TestCase):
    """부위 템플릿 배치 (D-22). 도안 값은 시험용이다."""

    def _spec(self, cull=True):
        return {"format": "drawsmith.template/1", "parts": [{
            "id": "face", "frame": {"origin": "head", "x": [1, 0, 0], "up": [0, 1, 0]},
            "surface": {"radii": [0.4, 0.5, 0.45]},
            "strokes": [{"id": "eye", "points": [{"lon": 20, "lat": 5}, {"lon": 35, "lat": 5}], "cull": cull},
                        {"id": "back", "points": [{"lon": 170, "lat": 0}, {"lon": 190, "lat": 0}], "cull": cull},
                        {"id": "mark", "points": [[0, 0, 0.5], [0.1, 0, 0.5]], "width": [1, 3]}]}]}

    def _place(self, spec, view="front", P=None, R=None):
        from drawsmith.figure import template as tp
        from drawsmith.geometry.camera import Camera
        cam = Camera.from_view(view)
        P = P or {"head": np.array([0.0, 6.8, 0.0])}
        px = lambda X: cam.to_pixels(np.asarray(X, float), 100, (300, 900))[0]
        return {s["id"]: s for s in tp.place(spec, P, {}, cam, px, "left", R)}

    def test_front_culls_back(self):
        out = self._place(self._spec())
        self.assertIn("face/eye", out)
        self.assertNotIn("face/back", out)
        self.assertEqual(len(out["face/eye"]["points"]), 9)     # 겉면 두 점 사이 보간
        x0, x1 = out["face/eye"]["points"][0][0], out["face/eye"]["points"][-1][0]
        self.assertGreater(x1, x0)                                 # lon +는 틀 x(인물 왼쪽) = 정면 화면 오른쪽
        self.assertEqual(out["face/mark"]["width"], [1.0, 3.0])
        self.assertIn("face/back", self._place(self._spec(cull=False)))
        spec = self._spec()
        spec["parts"][0]["strokes"].append({"id": "rim", "cull": True, "points": [
            {"p": [0.3, 0, 0], "n": [0, 0, -1]}, {"p": [0.3, -0.1, 0], "n": [0, 0, -1]},
            {"p": [0.3, -0.2, 0], "n": [0, 0, 1]}, {"p": [0.3, -0.3, 0], "n": [0, 0, 1]}]})
        rim = self._place(spec)["face/rim"]["points"]
        self.assertEqual(len(rim), 2)                              # 등진 법선 두 점은 빠짐

    def test_turned_head_moves_and_hides(self):
        a = np.radians(80)                                         # 고개를 인물 왼쪽으로 80° (y축 회전)
        R = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
        spec = self._spec()
        spec["parts"][0]["frame"] = {"origin": "head", "x": {"turn": ["head", [1, 0, 0]]}, "up": [0, 1, 0]}
        front = self._place(spec, R={"head": np.eye(3)})["face/eye"]["points"]
        self.assertNotIn("face/eye", self._place(spec, R={"head": R}))   # 고개를 왼쪽으로 돌리면 왼쪽(+x) 눈은 뒤로
        spec["parts"][0]["strokes"][0]["points"] = [{"lon": -20, "lat": 5}, {"lon": -35, "lat": 5}]
        turned = self._place(spec, R={"head": R})
        self.assertIn("face/eye", turned)                                # 오른쪽 눈은 앞으로 와서 보임
        self.assertNotEqual(front[0], turned["face/eye"]["points"][0])

    def test_errors(self):
        from drawsmith.figure import template as tp
        bad = [({"format": "x"}, "format"), ({"parts": []}, "parts"),
               ({"parts": [{"id": "a", "frame": {"origin": "head"}, "strokes": [{"id": "s", "points": [[0, 0, 0]] * 2}]}]}, "frame"),
               ({"parts": [{"id": "a", "frame": {"origin": "head", "x": [1, 0, 0], "up": [0, 1, 0]},
                            "strokes": [{"id": "s", "points": [{"lon": 0, "lat": 0}] * 2}]}]}, "points[0]"),
               ({"parts": [{"id": "a", "frame": {"origin": "head", "x": [1, 0, 0], "up": [0, 1, 0]},
                            "strokes": [{"id": "s", "points": [[0, 0, 0]] * 2, "width": [1]}]}]}, "width"),
               ({"parts": [{"id": "a", "frame": {"origin": "head", "x": [1, 0, 0], "up": [0, 1, 0]},
                            "strokes": [{"id": "s", "points": [{"p": [0, 0, 0], "n": [0, 0, 0]}] * 2}]}]}, "points[0]")]
        for patch, where in bad:
            spec = {"format": "drawsmith.template/1", **patch}
            with self.assertRaises(tp.TemplateError, msg=patch) as cm:
                self._place(spec)
            self.assertIn(where, cm.exception.where)

    def test_cli_place_add(self):
        tmp = Path(tempfile.mkdtemp())
        body = write(tmp / "b.json", {"skeleton": json.loads((FIX / "stick.skeleton.json").read_text())})
        spec = write(tmp / "t.json", {"format": "drawsmith.template/1", "parts": [{
            "id": "hand", "frame": {"origin": "arm.{side}.c", "x": {"turn": ["arm.{side}.b", [1, 0, 0]]},
                                    "up": {"turn": ["arm.{side}.b", [0, 1, 0]]}},
            "strokes": [{"id": "palm", "points": [[0, 0, 0], [0.1, -0.1, 0], [0, -0.2, 0]], "closed": True}]}]})
        d = tmp / "d.json"
        self.assertEqual(run("new", d, "--size", 400, 700, "--layer", "hand")[0], 0)
        code, out = run("place", body, FIX / "stick.pose.json", spec, "--scale", 100, "--fit", 400, 700,
                        "--add", d, "--json")
        self.assertEqual(code, 0, out)
        self.assertEqual(json.loads(out)["strokes"], ["hand/palm"])
        self.assertEqual([s["id"] for s in json.loads(d.read_text())["strokes"]], ["hand/palm"])
        code, out = run("place", body, FIX / "stick.pose.json", spec, "--json")
        self.assertEqual(code, 1)


class StyleTest(unittest.TestCase):
    """화풍 파일 체형 변형 (D-20). 배율 값은 시험용이다."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.body = {"skeleton": json.loads((FIX / "stick.skeleton.json").read_text()),
                     "sections": {"limb": [[0, .1, .1, .1, .1], [1, .06, .06, .06, .06]], "radii": [0.2, 0.3, 0.2]},
                     "landmarks": {"top": 6.0}}

    def style(self, body, **extra):
        return {"format": "drawsmith.style/1", "body": body, "line": {"ignored": True}, **extra}

    def test_apply_lengths_sections_values(self):
        before = json.dumps(self.body)
        out, n = st.apply(self.body, self.style({
            "lengths": {"leg.*.b": 1.5, "top": 2},
            "sections": {"limb": [2, 1, 1, 0.5], "radii": 1.5},
            "values": [{"path": ["skeleton", "joints", {"name": "root"}, "position", 1], "set": 5},
                       {"path": ["landmarks", "top"], "mul": 0.5}]}))
        self.assertEqual(json.dumps(self.body), before)   # 원본은 그대로
        J = {j["name"]: j for j in out["skeleton"]["joints"]}
        self.assertEqual(J["leg.left.b"]["length"], 3.0)
        self.assertEqual(J["top"]["length"], 2)
        self.assertEqual(J["spine"]["length"], 1)
        self.assertEqual(out["sections"]["limb"][0], [0, .2, .1, .1, .05])
        self.assertEqual(out["sections"]["radii"], [0.2 * 1.5, 0.3 * 1.5, 0.2 * 1.5])
        self.assertEqual(J["root"]["position"], [0, 5, 0])
        self.assertEqual(out["landmarks"]["top"], 3.0)
        self.assertEqual(n, {"lengths": 2, "sections": 2, "values": 2})

    def test_errors(self):
        bad = [({"lengths": {"nope*": 2}}, "body.lengths.nope*"), ({"lengths": {"top": 0}}, "body.lengths.top"),
               ({"sections": {"limb": [1, 2]}}, "body.sections.limb"), ({"sections": {"radii": [1, 2, 1, 1]}}, "body.sections.radii"),
               ({"values": [{"path": ["landmarks", "chin"], "mul": 2}]}, "body.values[0].path[1]"),
               ({"values": [{"path": ["skeleton", "joints", {"name": "x"}, "length"], "mul": 2}]}, "body.values[0].path[2]"),
               ({"values": [{"path": ["landmarks"], "mul": 2}]}, "body.values[0]"),
               ({"colors": {}}, "body")]
        for body, where in bad:
            with self.assertRaises(st.StyleError, msg=body) as cm:
                st.apply(self.body, self.style(body))
            self.assertEqual(cm.exception.where, where)
        with self.assertRaises(st.StyleError):
            st.apply(self.body, {"format": "x", "body": {}})

    def test_cli_skeleton_and_mass_follow_style(self):
        body = write(self.tmp / "b.json", self.body)
        sty = write(self.tmp / "s.json", self.style({"lengths": {"leg.*.b": 1.5}, "sections": {"limb": 2}}))
        args = ("skeleton", body, FIX / "stick.pose.json", "--scale", 100, "--json")
        _, a = run(*args)
        code, b = run(*args, "--style", sty)
        self.assertEqual(code, 0, b)
        bl = lambda o: {(x["from"], x["to"]): x["length"] for x in json.loads(o)["bones"]}
        self.assertAlmostEqual(bl(b)[("leg.left.a", "leg.left.b")], 3.0, places=4)
        self.assertEqual(bl(a)[("root", "spine")], bl(b)[("root", "spine")])
        self.assertEqual(json.loads(b)["style"], {"lengths": 1, "sections": 1, "values": 0})
        spec = write(self.tmp / "m.json", {"format": "drawsmith.masses/1", "masses": [
            {"name": "trunk", "axis": ["root", "top"], "front": [0, 0, 1], "out": [1, 0, 0], "section": "limb"}]})
        margs = ("mass", body, FIX / "stick.pose.json", spec, "--scale", 100, "--origin", 300, 800, "--json")
        run(*margs, "-o", self.tmp / "p1.json")
        code, out = run(*margs, "-o", self.tmp / "p2.json", "--style", sty)
        self.assertEqual(code, 0, out)
        width = lambda f: (lambda p: max(x for x, _ in p) - min(x for x, _ in p))(
            json.loads((self.tmp / f).read_text())["polygons"][0]["points"])
        self.assertAlmostEqual(width("p2.json") / width("p1.json"), 2, delta=0.15)
        code, out = run(*args, "--style", write(self.tmp / "bad.json", self.style({"lengths": {"zz": 2}})))
        self.assertEqual(code, 1)
        self.assertEqual(json.loads(out)["where"], "body.lengths.zz")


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


class SliceTest(unittest.TestCase):
    """t46: 폴리곤 단면 측정."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name) / "p.json"
        # 사각형 하나, U자 하나 (가로선이 두 구간으로 나뉨)
        self.path.write_text(json.dumps({"format": "drawsmith.polygons/1", "polygons": [
            {"id": "box", "points": [[0, 0], [100, 0], [100, 50], [0, 50]]},
            {"id": "u", "points": [[200, 0], [220, 0], [220, 80], [260, 80], [260, 0], [280, 0],
                                   [280, 100], [200, 100]]},
        ]}))

    def tearDown(self):
        self.tmp.cleanup()

    def test_y_width_and_spans(self):
        code, out = run("slice", self.path, "--y", 25, 40, "--json")
        self.assertEqual(code, 0)
        rows = {(r["id"], r["y"]): r for r in json.loads(out)["slices"]}
        self.assertEqual(rows[("box", 25.0)]["width"], 100.0)
        u = rows[("u", 40.0)]
        self.assertEqual(len(u["spans"]), 2)
        self.assertEqual(u["width"], 40.0)
        self.assertEqual(u["extent"], 80.0)

    def test_id_every_and_line(self):
        code, out = run("slice", self.path, "--id", "box", "--every", 20, "--json")
        self.assertEqual(code, 0)
        rows = json.loads(out)["slices"]
        self.assertEqual({r["id"] for r in rows}, {"box"})
        self.assertEqual([r["y"] for r in rows], [0.0, 20.0, 40.0])
        code, out = run("slice", self.path, "--line", 0, 0, 100, 50, "--json")
        r = json.loads(out)["slices"][0]
        self.assertAlmostEqual(r["width"], 111.803, places=3)

    def test_errors(self):
        code, out = run("slice", self.path, "--id", "nope", "--y", 1, "--json")
        self.assertEqual(code, 1)
        self.assertEqual(json.loads(out)["where"], "--id")
        code, out = run("slice", self.path, "--line", 5, 5, 5, 5, "--json")
        self.assertEqual(code, 1)
