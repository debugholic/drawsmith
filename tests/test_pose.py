"""자세와 얼굴 둘레 검사 (D-34). 몸은 세로로 선 통과 옆으로 뻗은 통이고, 얼굴은 통 위에 씌운 짧은 통이다."""
import copy
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from drawsmith.pose import bend, bones
from drawsmith.pose.bones import PoseError
from tests.test_figure import run

N = 32
BONES = {"format": "drawsmith.bones/1", "unit": 0.25,
         "bones": [{"name": "base"}, {"name": "mid", "parent": "base", "joint": "a"}, {"name": "top", "parent": "mid", "joint": [0, 2.0, 0]},
                   {"name": "one"}, {"name": "two"}, {"name": "three"}],
         "stack": [{"bone": "mid", "band": [0.7, 1.2]}, {"bone": "top", "band": [1.8, 2.3]}],
         "limbs": [{"name": "rod", "on": "mid", "bones": ["one", "two", "three"], "joints": ["b", "c", "d", "e"], "labels": [1, 2, 3]}],
         "parts": [{"bone": "top", "low": 0, "back": [1, 2], "ease": [-0.3, -0.08], "check": {"under": 0.07, "most": 1}}]}
JOINTS = {"a": [0, 1.0, 0], "b": [0.4, 1.5, 0], "c": [1.4, 1.5, -0.02], "d": [2.4, 1.5, 0], "e": [2.8, 1.5, 0]}
TURN = {"format": "drawsmith.turns/1", "turns": {"mid": {"yaw": 5}, "top": {"yaw": 25, "roll": -4}},
        "limbs": {"rod": {"at": [1.3, 0.6, 0.5], "pole": [0, 0, -1]}}}


def tube(rows: int, a: float, b: float, r: float) -> tuple[np.ndarray, np.ndarray]:
    """y를 따라 a에서 b까지 선 통. 줄마다 점 N개이고 첫 점이 앞(z)을 본다."""
    t = np.arange(N) * 2 * np.pi / N
    v = np.array([[r * np.sin(x), y, r * np.cos(x)] for y in np.linspace(a, b, rows) for x in t])
    i = np.arange((rows - 1) * N).reshape(-1, N)
    j = np.roll(i, -1, 1)
    return v, np.concatenate([np.stack([i, j, j + N], -1).reshape(-1, 3), np.stack([i, j + N, i + N], -1).reshape(-1, 3)])


class Posing(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        trunk, side = tube(41, 0, 2.6, 0.4), tube(41, 0.4, 2.8, 0.12)
        rod = side[0][:, [1, 0, 2]] + [0, 1.5, 0]
        self.rod, self.label = rod, np.where(rod[:, 0] < 1.4, 1, np.where(rod[:, 0] < 2.4, 2, 3))
        np.savez(self.dir / "body.npz", trunk_V=trunk[0], trunk_T=trunk[1], rod_V=rod, rod_T=side[1][:, ::-1], rod_J=self.label)
        self.write("body.json", {"arrays": "body.npz", "joints": JOINTS})
        self.face, faces = tube(57, 1.6, 3.0, 0.42)
        near = lambda x, y, z: int(np.argmin(np.linalg.norm(self.face - [x, y, z], axis=1)))
        self.marks = [near(0, 2.2, 0.42), near(0.42, 2.35, 0), near(-0.42, 2.35, 0)]
        self.write("mesh.json", {"vertices": self.face.tolist(), "faces": faces.tolist()})
        self.write("face.json", {"use": "mesh", "file": "mesh.json", "unit": 0.25, "marks": self.marks, "eyes": [{"center": [0.1, 2.7, 0.3]}]})
        self.write("bones.json", BONES)
        self.write("turns.json", TURN)

    def write(self, name: str, d: dict) -> None:
        (self.dir / name).write_text(json.dumps(d), encoding="utf-8")

    def read(self, name: str) -> dict:
        return json.loads((self.dir / name).read_text(encoding="utf-8"))

    def pose(self, face=True, out="posed") -> tuple[int, dict]:
        code, text = run("pose", self.dir / "bones.json", self.dir / "turns.json", "--body", self.dir / "body.json",
                         *(["--face", self.dir / "face.json"] if face else []), "-o", self.dir / out, "--json")
        return code, json.loads(text)

    def test_face_rim_follows_its_own_bone(self):
        """돌린 뒤에도 둘레와 그 밑 살은 지은 모양 그대로이고, 눈도 같은 뼈를 따른다."""
        code, info = self.pose()
        self.assertEqual(code, 0, info)
        self.assertLess(info["checks"][0]["off_mm"], 0.5)
        r, to = (np.array(x) for x in info["frames"]["top"])
        got, up = np.array(self.read("posed.mesh.json")["vertices"]), self.face[:, 1] > 2.35
        np.testing.assert_allclose(got[up], self.face[up] @ r.T + to, atol=2e-4)
        np.testing.assert_allclose(self.read("posed.face.json")["eyes"][0]["center"], r @ [0.1, 2.7, 0.3] + to, atol=2e-4)
        self.assertEqual(self.read("posed.face.json")["file"], "posed.mesh.json")

    def test_rim_that_follows_the_bone_below_is_refused(self):
        """턱 밑이 아래 뼈를 따라가 한쪽이 튀어나오던 잘못. 걸리면 파일을 하나도 남기지 않는다."""
        d = copy.deepcopy(BONES)
        d["parts"][0]["ease"] = [-0.1, 0.2]
        self.write("bones.json", d)
        code, info = self.pose()
        self.assertEqual((code, info["ok"], info["where"]), (1, False, "parts[0].check"))
        self.assertIn("mm 벗어났습니다", info["error"])
        self.assertEqual(list(self.dir.glob("posed*")), [])

    def test_no_turn_leaves_everything_in_place(self):
        self.write("turns.json", {"format": "drawsmith.turns/1"})
        code, info = self.pose()
        self.assertEqual(code, 0, info)
        with np.load(self.dir / "body.npz") as a, np.load(self.dir / "posed.npz") as b:
            for k in a.files:
                np.testing.assert_allclose(a[k], b[k], atol=1e-5)
        np.testing.assert_allclose(self.read("posed.mesh.json")["vertices"], self.face, atol=2e-5)

    def test_limb_reaches_and_keeps_its_length(self):
        code, info = self.pose()
        self.assertEqual(code, 0, info)
        j = {k: np.array(v) for k, v in self.read("posed.json")["joints"].items()}
        np.testing.assert_allclose(j["d"], TURN["limbs"]["rod"]["at"], atol=1e-6)
        for a, b in ("bc", "cd", "de"):
            self.assertAlmostEqual(np.linalg.norm(j[a] - j[b]), np.linalg.norm(np.subtract(JOINTS[a], JOINTS[b])), places=6)
        with np.load(self.dir / "posed.npz") as z:
            tip = self.rod[:, 0] > 2.75
            self.assertLess(np.linalg.norm(z["rod_V"][tip].mean(0) - j["e"]), 0.05)

    def test_every_point_is_shared_out_whole(self):
        """뼈의 몫을 더하면 어디서나 1이다. 1이 아니면 살이 원점 쪽으로 줄거나 부푼다."""
        b = bones.check(copy.deepcopy(BONES))
        b["stack"][1]["band"] = [0.9, 1.6]                     # 두 뼈의 띠가 겹쳐도
        w = bend.stacked(b, self.face)
        np.testing.assert_allclose(w.sum(1), 1, atol=1e-12)
        np.testing.assert_allclose(bend.attached(b, b["parts"][0], self.face, self.face[self.marks]).sum(1), 1, atol=1e-12)

    def test_turning_without_the_face_warns(self):
        code, info = self.pose(face=False)
        self.assertEqual(code, 0, info)
        self.assertEqual(len(info["warnings"]), 1)
        self.assertFalse((self.dir / "posed.face.json").exists())

    def test_mistakes_are_named(self):
        def bad(change) -> str:
            d = copy.deepcopy(BONES)
            change(d)
            with self.assertRaises(PoseError) as e:
                bones.check(d)
            return e.exception.where

        self.assertEqual(bad(lambda d: d["bones"][1].update(parent="none")), "bones[1]")
        self.assertEqual(bad(lambda d: d["stack"][0].update(band=[1.2, 0.7])), "stack[0].band")
        self.assertEqual(bad(lambda d: d["limbs"][0]["joints"].pop()), "limbs[0]")
        self.assertEqual(bad(lambda d: d["parts"][0].pop("check")), "parts[0]")
        self.assertEqual(bad(lambda d: d["parts"][0].update(colour="red")), "parts[0]")
        for turn, where in (({"turns": {"none": {"yaw": 1}}}, "turns.none"), ({"turns": {"one": {"yaw": 1}}}, "turns.one"),
                            ({"turns": {"top": {"tilt": 1}}}, "turns.top"), ({"limbs": {"rod": {"at": [0, 0, 0]}}}, "limbs.rod.pole")):
            self.write("turns.json", {"format": "drawsmith.turns/1", **turn})
            code, info = self.pose()
            self.assertEqual((code, info["where"]), (1, where))


if __name__ == "__main__":
    unittest.main()
