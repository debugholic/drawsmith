"""얼굴 고치기 (ARCHITECTURE.md D-41). 공을 눌러 만든 장난감 얼굴로 확인한다."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from drawsmith import cli
from drawsmith.figure import reface
from drawsmith.figure.figure import FigureError

SPEC = {"format": reface.FORMAT}


def toy(flip=False, scale=1.0, move=(0, 0, 0)):
    """(메시, 장면 항목). 앞이 +z인 납작한 공에 기준점 68개를 얹고, 두 눈 자리의 면을 눈구멍으로 친다."""
    n = 41
    a, b = np.meshgrid(np.linspace(-np.pi, np.pi, 2 * n), np.linspace(-1.45, 1.45, n))
    v = np.stack([np.cos(b) * np.sin(a) * 8, np.sin(b) * 11 - 3, np.cos(b) * np.cos(a) * 9 - 4], -1).reshape(-1, 3)
    i = np.arange(n * 2 * n).reshape(n, 2 * n)
    faces = np.stack([i[:-1, :-1], i[:-1, 1:], i[1:, 1:], i[1:, :-1]], -1).reshape(-1, 4)

    def near(x, y):
        return int(np.argmin(np.hypot(v[:, 0] - x, v[:, 1] - y) - v[:, 2]))
    at = [(7 * np.sin(t), -2 - 9 * np.cos(t)) for t in np.linspace(-1.4, 1.4, 17)]
    at += [(x, 2.4) for x in np.linspace(-5, 5, 10)] + [(0, y) for y in (0, -1.2, -2.4, -3.6)] + [(x, -5) for x in np.linspace(-1.3, 1.3, 5)]
    for s in (-1, 1):
        at += [(s * 3.3 + 1.3 * np.cos(t), 0.6 * np.sin(t)) for t in np.pi - np.arange(6) * np.pi / 3]
    at += [(2.4 * np.cos(t), -7.4 + np.sin(t)) for t in np.pi - np.arange(12) * np.pi / 6] + [(1.6 * np.cos(t), -7.4 + 0.3 * np.sin(t)) for t in np.pi - np.arange(8) * np.pi / 4]
    eyes = [{"center": [s * 3.3, 0, 2.6], "radius": 1.6} for s in ((1, -1) if not flip else (-1, 1))]
    hole = np.min([np.hypot((v[:, 0] - s * 3.3) / 1.2, v[:, 1] / 0.6) for s in (1, -1)], 0) < 1
    for e in eyes:
        e.update(center=(np.array(e["center"]) * scale + move).tolist(), radius=e["radius"] * scale)
    mesh = {"format": "drawsmith.mesh/1", "vertices": (v * scale + move).tolist(), "faces": faces.tolist(), "bones": ["main", "hole"], "vertex_bone": (hole & (v[:, 2] > 0)).astype(int).tolist()}
    return mesh, {"use": "mesh", "file": "face.json", "marks": [near(*p) for p in at], "eyes": eyes, "flesh": ["hole"], "skin": "tan"}


def points(mesh) -> np.ndarray:
    return np.array(mesh["vertices"])


class Reface(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mesh, cls.thing = toy()

    def test_nothing_asked_nothing_moves(self):
        mesh, thing = reface.reface(self.mesh, self.thing, SPEC)
        far = np.linalg.norm(points(mesh) - points(self.mesh), axis=1)
        eyes = np.min([np.linalg.norm(points(self.mesh) - e["center"], axis=1) for e in self.thing["eyes"]], 0)
        self.assertLess(far[eyes > 4].max(), 1e-3)                                  # 눈꺼풀은 눈알 밖으로 밀릴 수 있다
        self.assertEqual(thing["eyes"], self.thing["eyes"])

    def test_form_takes_the_big_shape_and_keeps_the_small(self):
        """form은 다른 머리의 큰 형태로 가면서 제 잔 굴곡과 눈매는 지킨다."""
        size = 6.6                                                                   # 두 눈알 사이
        old = points(self.mesh)
        out = old - [0, -3, -4]
        out /= np.linalg.norm(out, axis=1, keepdims=True)
        fine = .15 * np.sin(old[:, 1:2] * 2 * np.pi / 1.2) * (old[:, 1:2] < -3)       # 물결의 길이 1.2는 wave보다 짧다
        bumpy, wide = {**self.mesh, "vertices": (old + out * fine).tolist()}, {**self.mesh, "vertices": (old * [1.1, 1, 1]).tolist()}
        with tempfile.TemporaryDirectory() as t:
            (Path(t) / "wide.json").write_text(json.dumps(wide), encoding="utf-8")
            d = reface.check({**SPEC, "form": {"to": "wide.json", "wave": 3 / size}}, str(Path(t) / "spec.json"))
            new = points(reface.reface(bumpy, self.thing, d)[0])
            for bad in ({}, {"to": "wide.json", "wave": 0}, {"to": "wide.json", "much": 1}):
                with self.assertRaises(FigureError):
                    reface.check({**SPEC, "form": bad}, "spec.json")
        eyes = np.min([np.linalg.norm(old - e["center"], axis=1) for e in self.thing["eyes"]], 0)
        side = (np.abs(old[:, 0]) > 6.5) & (old[:, 1] < -3) & (old[:, 1] > -8) & (eyes > 4)
        self.assertAlmostEqual(np.median(new[side, 0] / (old + out * fine)[side, 0]), 1.1, delta=.02)      # 큰 형태는 옮겨 갔다
        low = side & (np.abs(fine[:, 0]) > .1)
        kept = ((new - old * [1.1, 1, 1]) * out).sum(1)[low]
        self.assertGreater(np.polyfit(fine[low, 0], kept, 1)[0], .6)                 # 잔 굴곡은 남았다
        hole = np.array(self.mesh["vertex_bone"]) == 1
        np.testing.assert_allclose(new[hole], points(reface.reface(bumpy, self.thing, SPEC)[0])[hole], atol=1e-3)

    def test_marks_go_and_back_stays(self):
        d = {**SPEC, "moves": [{"marks": [48, 68], "scale": [0.5, 1, 1], "move": [0, 0.1, 0]}]}
        old, new, ids = points(self.mesh), points(reface.reface(self.mesh, self.thing, d)[0]), self.thing["marks"][48:68]
        self.assertAlmostEqual(np.ptp(new[ids, 0]) / np.ptp(old[ids, 0]), 0.5, delta=0.05)
        self.assertAlmostEqual((new - old)[ids, 1].mean(), 0.66, delta=0.05)        # 길이는 눈 사이(6.6)의 배수
        self.assertLess(np.abs(new - old)[old[:, 2] < -8].max(), 0.05)

    def test_eyes_keep_shape(self):
        mesh, thing = reface.reface(self.mesh, self.thing, {**SPEC, "eyes": {"move": [0, -0.1, 0]}})
        for a, b in zip(self.thing["eyes"], thing["eyes"]):
            np.testing.assert_allclose(np.subtract(b["center"], a["center"]), [0, -0.66, 0], atol=1e-3)
            self.assertAlmostEqual(a["radius"], b["radius"], places=4)
        _, big = reface.reface(self.mesh, self.thing, {**SPEC, "eyes": {"scale": 1.25}})
        for a, b in zip(self.thing["eyes"], big["eyes"]):
            self.assertAlmostEqual(b["center"][2] + b["radius"], a["center"][2] + a["radius"], places=3)        # 앞은 제자리

    def test_same_file_for_other_size_and_order(self):
        d = {**SPEC, "moves": [{"marks": [0, 17], "each": [[0.01 * (i - 8), 0.02, 0] for i in range(17)]}], "push": [{"at": [0.7, -0.7], "move": [0.05, 0, 0.1]}]}
        one = points(reface.reface(self.mesh, self.thing, d)[0])
        for flip, scale, move in ((True, 1.0, (0, 0, 0)), (False, 2.0, (5, 160, 3))):
            mesh, thing = toy(flip, scale, move)
            np.testing.assert_allclose((points(reface.reface(mesh, thing, d)[0]) - move) / scale, one, atol=0.02)

    def test_push_both_sides(self):
        d = {**SPEC, "push": [{"at": [0.7, -0.7], "move": [0.05, 0, 0.1]}]}
        move = points(reface.reface(self.mesh, self.thing, d)[0]) - points(self.mesh)
        old = points(self.mesh)
        for s in (1, -1):
            on = (s * old[:, 0] > 3) & (move[:, 2] > 0.3)
            self.assertTrue(on.any())
            self.assertGreater((s * move[on, 0]).mean(), 0.1)

    def test_calm_spares_lips(self):
        mesh = json.loads(json.dumps(self.mesh))
        v, rng = points(mesh), np.random.default_rng(1)
        v += rng.normal(0, 0.05, v.shape)
        mesh["vertices"] = v.tolist()
        d = {**SPEC, "calm": {"times": 20, "height": [-1.6, 0.2], "front": [-0.6, -0.4], "lids": [0.04, 0.14], "spare": [{"marks": [[48, 68]], "far": [0.13, 0.27]}]}}
        plain, soft = (points(reface.reface(mesh, self.thing, x)[0]) for x in (SPEC, d))
        ids = self.thing["marks"]
        self.assertLess(np.abs(soft - plain)[ids[48:68]].max(), 1e-9)
        self.assertGreater(np.linalg.norm(soft - plain, axis=1).max(), 0.05)

    def test_eyes_apart_and_sides(self):
        _, thing = reface.reface(self.mesh, self.thing, {**SPEC, "eyes": {"apart": 0.1, "scale": [1.2, 1.1, 1]}})
        for a, b in zip(self.thing["eyes"], thing["eyes"]):
            self.assertAlmostEqual(abs(b["center"][0]) - abs(a["center"][0]), 0.66, places=3)
            self.assertAlmostEqual(b["radius"] / a["radius"], 1.2, places=3)                       # 눈알은 옆의 배수로 큰다
        old, new = points(self.mesh), points(reface.reface(self.mesh, self.thing, {**SPEC, "sides": [0.6, 1.0, 0.1]})[0])
        out, mid = np.abs(old[:, 0]) > 7, (np.abs(old[:, 0]) < 1) & (old[:, 2] < 0)
        np.testing.assert_allclose((np.abs(old) - np.abs(new))[out, 0], 0.66, atol=0.05)
        self.assertLess(np.abs(new - old)[mid].max(), 1e-2)

    def test_ridge_rises_on_both_sides_only(self):
        d = {**SPEC, "ridges": [{"path": [[0.8, -0.6], [0.6, -1.0]], "move": [0, 0, 0.1], "wide": 0.08}]}
        old, new = points(self.mesh), points(reface.reface(self.mesh, self.thing, d)[0])
        up = (new - old)[:, 2]
        for side in (1, -1):
            here = np.argmin(np.hypot(old[:, 0] - side * 0.7 * 6.6, old[:, 1] + 0.8 * 6.6) - old[:, 2] * 0.1)
            self.assertGreater(up[here], 0.3)
        self.assertLess(np.abs(up[(np.abs(old[:, 0]) < 1) & (old[:, 1] < -4)]).max(), 0.05)

    def test_skin_and_hair_merge(self):
        _, thing = reface.reface(self.mesh, self.thing, {**SPEC, "skin": {"crease": 0.1}, "hair": {"brows": 0.5}})
        self.assertEqual((thing["skin"], thing["hair"]), ({"like": "tan", "crease": 0.1}, {"brows": 0.5}))
        self.assertEqual(self.thing["skin"], "tan")

    def test_meet_closes_the_gap(self):
        face = reface.Face(self.mesh, self.thing)
        d = {"format": reface.FORMAT, "meet": [{"pairs": [[61, 67], [62, 66], [63, 65]], "ends": [48, 54], "drop": 0.02, "gap": 0.002}]}
        p = np.array(reface.reface(self.mesh, self.thing, d)[0]["vertices"])
        at = face.enter(p)[face.marks]
        self.assertLess(np.ptp(at[[61, 62, 63], 1]), 0.02)
        self.assertLess(np.abs(at[[61, 62, 63], 1] - at[[67, 66, 65], 1] - 0.004).max(), 0.02)
        for bad in ({"pairs": []}, {"pairs": [[61, 90]]}, {"pairs": [[37, 41]]}):
            with self.subTest(bad), self.assertRaises(FigureError):
                reface.reface(self.mesh, self.thing, {**d, "meet": [bad]})

    def test_errors(self):
        for d in ({**SPEC, "moves": [{"marks": [30, 40], "move": [0, 0, 0]}]}, {**SPEC, "moves": [{"marks": [0, 90]}]}, {**SPEC, "moves": [{"marks": [0, 17], "each": [[0, 0, 0]]}]}):
            with self.subTest(d), self.assertRaises(FigureError):
                reface.reface(self.mesh, self.thing, d)
        with self.assertRaises(FigureError):
            reface.check({**SPEC, "extra": 1}, "시험")

    def test_command(self):
        with tempfile.TemporaryDirectory() as box:
            box = Path(box)
            (box / "new").mkdir()
            (box / "face.json").write_text(json.dumps(self.mesh), encoding="utf-8")
            (box / "spec.json").write_text(json.dumps(SPEC), encoding="utf-8")
            scene = {"format": "drawsmith.scene/1", "warp": "w.json", "things": [{"use": "object", "file": "cup.json"}, self.thing]}
            (box / "scene.json").write_text(json.dumps(scene), encoding="utf-8")
            self.assertEqual(cli.main(["reface", str(box / "scene.json"), "--with", str(box / "spec.json"), "-o", str(box / "new" / "out.json"), "--json"]), 0)
            out = json.loads((box / "new" / "out.json").read_text(encoding="utf-8"))
            self.assertEqual(out["things"][1]["file"], "out.mesh.json")
            self.assertTrue((box / "new" / "out.mesh.json").exists())
            self.assertEqual(out["things"][0]["file"], str((box / "cup.json").resolve()))
            self.assertEqual(out["warp"], str((box / "w.json").resolve()))
            scene["things"].pop()
            (box / "scene.json").write_text(json.dumps(scene), encoding="utf-8")
            self.assertEqual(cli.main(["reface", str(box / "scene.json"), "--with", str(box / "spec.json"), "-o", str(box / "out.json"), "--json"]), 1)


if __name__ == "__main__":
    unittest.main()
