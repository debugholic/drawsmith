"""입체 몸 → 그림 선 (D-25, D-26). 몸 꾸러미는 저장소에 없으므로 공·골 같은 작은 모양으로 본다."""
import contextlib
import io
import json
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np

from drawsmith import cli
from drawsmith.drawing import document
from drawsmith.figure import figure as fg
from drawsmith.figure import sketch

CAM = {"yaw": 0.0, "pitch": 0.0, "target": [0, 0, 0], "scale": 100.0, "origin": [150.0, 150.0], "size": [300, 300]}


def ball(r=1.0, at=(0, 0, 0), n=48, name="body", bump=None):
    """위도·경도 공. 극점은 따로 (넓이 0인 면이 없게)."""
    th = np.linspace(0, np.pi, n + 1)[1:-1]; ph = np.linspace(0, 2 * np.pi, 2 * n, endpoint=False)
    d = np.array([[np.sin(t) * np.sin(p), np.cos(t), np.sin(t) * np.cos(p)] for t in th for p in ph] + [[0, 1, 0], [0, -1, 0]])
    m, k = len(th), 2 * n; T = []
    for i in range(m - 1):
        for j in range(k):
            a, b, c, e = i * k + j, i * k + (j + 1) % k, (i + 1) * k + j, (i + 1) * k + (j + 1) % k
            T += [[a, c, b], [b, c, e]]
    T += [[m * k, j, (j + 1) % k] for j in range(k)] + [[m * k + 1, (m - 1) * k + (j + 1) % k, (m - 1) * k + j] for j in range(k)]
    rr = np.full(len(d), r) if bump is None else r * bump(d)
    V = d * rr[:, None] + np.array(at)
    return {"name": name, "V": V, "C": np.full((len(V), 3), 0.7), "J": np.zeros(len(V), np.uint8), "T": np.array(T)}


def run(argv):
    with contextlib.redirect_stdout(io.StringIO()):
        return cli.main(argv)


class SketchTest(unittest.TestCase):
    def test_ball_contour_is_a_circle(self):
        sc = sketch.Scene([ball()], CAM, CAM["size"])
        c = sketch.contours(sc, sketch.DEFAULTS["contour"])
        P = np.concatenate([x["points"] for x in c])
        r = np.hypot(P[:, 0] - 150, P[:, 1] - 150)
        self.assertLess(np.abs(r - 100).max(), 0.6)
        self.assertGreater(sum(sketch.length(x["points"]) for x in c), 0.95 * 2 * np.pi * 100)
        self.assertGreater(np.mean(np.concatenate([x["outer"] for x in c])), 0.95)

    def test_hidden_contour_is_left_out(self):
        far = ball(0.5, (0, 0, -3)); near = ball(1.0, (0, 0, 1), name="head")
        sc = sketch.Scene([far, near], CAM, CAM["size"])
        P = np.concatenate([x["points"] for x in sketch.contours(sc, sketch.DEFAULTS["contour"])])
        self.assertGreater(np.hypot(P[:, 0] - 150, P[:, 1] - 150).min(), 95)   # 뒤에 가려진 작은 공의 선은 없음

    def test_groove_becomes_a_crease(self):
        sc = sketch.Scene([ball(n=90, bump=lambda d: 1 - 0.05 * np.exp(-(d[:, 0] / 0.05) ** 2))], CAM, CAM["size"])   # 가운데 세로 골
        opt = sketch.settings({"format": sketch.SKETCH_FORMAT, "crease": {"low": 0.01, "high": 0.02}})["crease"]
        c = sketch.creases(sc, opt)
        self.assertTrue(c)
        best = max(c, key=lambda x: sketch.length(x["points"]))
        self.assertGreater(sketch.length(best["points"]), 100)
        self.assertLess(np.abs(best["points"][:, 0] - 150).mean(), 1.0)   # 골 가운데를 따라감
        self.assertEqual(sketch.creases(sketch.Scene([ball()], CAM, CAM["size"]), opt), [])   # 매끈한 공에는 골이 없음

    def test_hatch_only_on_the_dark_side(self):
        sc = sketch.Scene([ball()], CAM, CAM["size"])
        opt = sketch.settings({"format": sketch.SKETCH_FORMAT, "contour": None, "crease": None, "tone": None, "hair": None, "border": None,
                               "hatch": {"layer": "hatch", "light": [-1, 0, 0], "levels": [{"below": 0.0, "angle": 90, "step": 6, "width": 1, "alpha": 0.5}]}})
        P = np.concatenate([np.array(s["points"]) for s in sketch.strokes(sc, opt)])
        self.assertGreater(P[:, 0].min(), 145)
        self.assertEqual(sketch.layers(opt), ["hatch"])

    def test_hatch_wraps_around_a_pole(self):
        th = np.linspace(0, 2 * np.pi, 96, endpoint=False); ys = np.linspace(-1.2, 1.2, 60)   # 세로 기둥
        V = np.array([[0.6 * np.sin(t), y, 0.6 * np.cos(t)] for y in ys for t in th]); T = []
        for i in range(59):
            for j in range(96):
                a, b, c, e = i * 96 + j, i * 96 + (j + 1) % 96, (i + 1) * 96 + j, (i + 1) * 96 + (j + 1) % 96
                T += [[a, b, c], [b, e, c]]
        sc = sketch.Scene([{"name": "body", "V": V, "C": np.full((len(V), 3), 0.7), "J": np.zeros(len(V), np.uint8), "T": np.array(T)}], CAM, CAM["size"])
        x, y = sketch.form_field(sc, 3.0, 90.0, 1.0)   # 기울 방향(세로)을 주어도 기둥을 감는 가로로
        self.assertGreater(np.abs(x[150, 130:170]).min(), 0.95)
        lines = sketch.flow_lines(sc.mask, (x, y), 0.0, 8, 20, 200)
        self.assertGreater(len(lines), 10)
        self.assertGreater(np.median([abs(P[-1, 0] - P[0, 0]) / sketch.length(P) for P in lines]), 0.9)

    def test_same_input_same_strokes(self):
        a, b = (sketch.strokes(sketch.Scene([ball()], CAM, CAM["size"]), sketch.settings(None)) for _ in range(2))
        self.assertEqual(json.dumps(a), json.dumps(b))

    def test_settings_errors(self):
        for bad in ({"format": "x"}, {"format": sketch.SKETCH_FORMAT, "contuor": {}}):
            with self.assertRaises(sketch.SketchError):
                sketch.settings(bad)

    def test_command_writes_and_replaces(self):
        with tempfile.TemporaryDirectory() as tmp:
            f, d = Path(tmp) / "a.json", Path(tmp) / "d.json"
            fg.save(f, {"parts": [ball()], "muscle": 1, "fat": 1, "face": None, "names": [], "joints": []}, CAM)
            self.assertEqual(run(["sketch", str(f), "--add", str(d), "--json"]), 0)
            one = document.load(d)
            self.assertTrue(one["strokes"])
            self.assertEqual(run(["sketch", str(f), "--add", str(d), "--json"]), 0)
            self.assertEqual(len(document.load(d)["strokes"]), len(one["strokes"]))   # 다시 돌리면 바꿈, 쌓이지 않음


class EngineTest(unittest.TestCase):
    def test_missing_pack_is_an_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(fg.FigureError):
                fg.load_pack(tmp)

    @unittest.skipUnless(shutil.which("node"), "node가 없음")
    def test_engine_files_parse(self):
        for f in sorted(fg.ENGINE.glob("*.js")):
            r = subprocess.run(["node", "--check", str(f)], capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, f"{f.name}: {r.stderr[:300]}")

    def test_engine_has_no_screen_code(self):   # 엔진은 화면 없이 도는 셈만
        for f in fg.ENGINE.glob("*.js"):
            text = f.read_text(encoding="utf-8")
            for word in ("THREE.", "document.", "window.", "localStorage"):
                self.assertNotIn(word, text, f.name)


if __name__ == "__main__":
    unittest.main()
