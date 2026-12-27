"""획의 구간을 이어 한 획으로 긋기 (D-44)."""
import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from drawsmith import cli
from drawsmith.drawing import document, link
from drawsmith.drawing.document import DrawingError


def drawing(*strokes) -> dict:
    doc = document.new_drawing(400, 400)
    doc["layers"].append({"id": "line", "visible": True})
    doc["strokes"] = [{"id": name, "layer": "line", "order": i, "points": np.asarray(p, float).tolist(), "width": w, "alpha": 1.0} for i, (name, p, w) in enumerate(strokes)]
    return doc


def plan(*lines, **top) -> dict:
    return link.known({"format": link.FORMAT, **top, "lines": [link.known(x, link.LINE, "") for x in lines]}, link.TOP, "")


X = np.arange(0, 301, 5.0)
FLAT = np.c_[X, np.full_like(X, 100)]


class Link(unittest.TestCase):
    def test_sections_and_points_become_one_stroke(self):
        down = np.c_[np.full(41, 320.0), np.arange(120, 321, 5.0)]
        doc = drawing(("a", FLAT, 4), ("b", down[::-1], 6))
        out, report = link.link(doc, plan({"id": "one", "path": [{"from": "a", "start": [50, 100], "end": [290, 100]}, [[312, 104]], {"from": "b", "start": [320, 120], "end": [320, 300]}], "taper": [.1, .1]}))
        self.assertEqual((len(out), report["dropped"], report["loose"]), (1, 2, []))
        p = np.array(out[0]["points"])
        np.testing.assert_allclose(p[[0, -1]], [[50, 100], [320, 300]], atol=0.01)       # 거꾸로 뽑힌 획도 적은 방향대로
        self.assertLess(np.linalg.norm(np.diff(p, axis=0), axis=1).max(), 2.5)            # 끊긴 자리가 없다
        self.assertEqual(out[0]["width"][0], 5)                                          # 쓴 획들의 굵기
        self.assertLess(np.abs(p[:100, 1] - 100).max(), 0.1)                                         # 구간은 제자리

    def test_plain_end_meets_the_other_line(self):
        doc = drawing(("a", FLAT, 4))
        lines = [{"id": "floor", "path": [{"from": "a"}], "taper": [.1, .1]}, {"id": "leg", "path": [[[150, 300], [150, 200], [150, 102.5]]], "width": 3, "taper": [.1, 0]},
                 {"id": "over", "path": [[[200, 98], [200, 200], [200, 300]]], "width": 3, "taper": [0, .1]}, {"id": "lost", "path": [[[20, 300], [20, 200], [20, 150]]], "width": 3, "taper": [.1, 0]}]
        out, report = link.link(doc, plan(*lines))
        got = {s["id"]: np.array(s["points"]) for s in out}
        np.testing.assert_allclose(got["leg"][-1], [150, 100], atol=0.05)                 # 못 미친 끝
        np.testing.assert_allclose(got["over"][0], [200, 100], atol=0.05)                 # 지나친 끝
        np.testing.assert_allclose(got["leg"][0], [150, 300], atol=0.05)
        self.assertEqual(report["loose"], ["lost 끝"])

    def test_keep_and_scale(self):
        doc = drawing(("hand/1", FLAT, 4), ("hands", FLAT, 4), ("a", FLAT, 4))
        out, report = link.link(doc, plan({"id": "x", "path": [[[10, 10], [60, 60]]], "width": 2, "taper": [.1, .1]}, keep=["hand"], scale=2))
        self.assertEqual([s["id"] for s in out], ["hand/1", "x"])
        self.assertEqual((out[1]["points"][-1], out[1]["width"][0], report["dropped"]), ([120, 120], 4, 2))

    def test_border_between_parts(self):
        with tempfile.TemporaryDirectory() as tmp:
            y, x = np.mgrid[:200, :200]
            edge = 100 + 20 * np.sin(x / 30)
            top, low = (y < edge) & (x > 20) & (x < 180), (y >= edge) & (x > 20) & (x < 180) & (y < 190)
            cells = str(Path(tmp) / "c.npz")
            np.savez(cells, names=np.array(["cloth", "skin"]), shares=np.stack([top, low], -1).astype("u1") * 255)
            path = lambda pair, a, b: [{"between": pair, "start": a, "end": b}]
            got = lambda p: np.array(link.link(drawing(), plan({"id": "hem", "path": p, "width": 3, "taper": [.1, .1]}), cells)[0][0]["points"])
            p = got(path(["cloth", "skin"], [60, 240], [340, 200]))                       # 그림은 400, 값은 200칸
            self.assertLess(np.abs(p[:, 1] / 2 - (100 + 20 * np.sin(p[:, 0] / 60))).max(), 1.5)
            self.assertLess(p[0, 0], p[-1, 0])
            p = got(path(["skin", "none"], [80, 380], [320, 380]))
            self.assertLess(np.abs(p[:, 1] - 380).max(), 1.5)
            with self.assertRaises(DrawingError):
                got(path(["cloth", "hat"], [60, 240], [340, 200]))

    def test_command_and_errors(self):
        with tempfile.TemporaryDirectory() as tmp:
            a, b, w = (str(Path(tmp) / n) for n in ("a.json", "b.json", "w.json"))
            doc = drawing(("a", FLAT, 4))
            doc["erasers"] = [{"id": "e", "layers": ["line"], "order": 1, "points": [[0, 100], [50, 100]], "width": 8}]
            document.save(doc, a)

            def run(line) -> tuple[int, str]:
                Path(w).write_text(json.dumps({"format": link.FORMAT, "lines": [line]}), encoding="utf-8")
                out = io.StringIO()
                with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
                    return cli.main(["link", a, "--with", w, "-o", b, "--json"]), out.getvalue()

            code, said = run({"id": "x", "path": [{"from": "a"}]})
            self.assertEqual((code, json.loads(said)["loose"]), (0, ["x 처음", "x 끝"]))
            new = document.load(b)
            self.assertEqual(([s["id"] for s in new["strokes"]], new["erasers"]), (["x"], []))
            for bad in ({"id": "x", "path": [{"from": "z"}]}, {"id": "x", "path": [[[0, 0], [9, 9]]]}, {"id": "x", "path": []}, {"id": "x", "path": [{"from": "a"}], "size": 3},
                        {"id": "x", "path": [{"between": ["a", "b"], "start": [0, 0], "end": [1, 1]}]}):
                self.assertEqual(run(bad)[0], 1, bad)


if __name__ == "__main__":
    unittest.main()
