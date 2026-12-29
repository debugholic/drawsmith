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

    def bent_rod(self, limits=None, **want) -> tuple[int, dict]:
        """가운데가 앞(z)으로 접히고 끝이 아래(-y)로 숙이는 통."""
        d = copy.deepcopy(BONES)
        d["limbs"][0].update(fold=[0, 0, 1], face=[0, -1, 0], limits=limits or {"roll": [-90, 90], "fold": [0, 150], "turn": [-80, 80], "bow": [-70, 80], "side": [-20, 30]})
        self.write("bones.json", d)
        self.write("turns.json", {"format": "drawsmith.turns/1", "limbs": {"rod": want}})
        return self.pose(face=False)

    def test_joint_angles_are_measured(self):
        """적은 각이 잰 각으로 그대로 나오고, 가운데는 정한 쪽으로만 접힌다."""
        code, info = self.bent_rod(at=[1.0, 1.5, 0.9], pole=[0.5, 0, -1], turn=30, end={"bow": 25, "side": -12})
        self.assertEqual(code, 0, info)
        got = info["angles"]["rod"]
        for k, v in {"turn": 30, "bow": 25, "side": -12, "roll": 0}.items():
            self.assertAlmostEqual(got[k], v, delta=0.6, msg=k)
        far, j = np.hypot(0.6, 0.9), self.read("posed.json")["joints"]
        self.assertAlmostEqual(got["fold"], 180 - 2 * np.degrees(np.arcsin(far / 2 / np.hypot(1, 0.02))), delta=0.5)
        np.testing.assert_allclose(j["d"], [1.0, 1.5, 0.9], atol=1e-3)
        r = np.array(info["frames"]["one"][0])
        up, low = np.subtract(j["c"], j["b"]), np.subtract(j["d"], j["c"])
        self.assertGreater((r @ [0, 0, 1]) @ (low - (low @ up) * up / (up @ up)), 0.5)

    def test_joint_bent_past_its_limit_is_refused(self):
        """끝을 자리에 대는 데만 맞추어 이음매가 거꾸로 꺾이던 잘못. 넘은 이음매와 각을 모두 적는다."""
        code, info = self.bent_rod(at=[1.0, 1.5, 0.9], pole=[0.5, 0, -1], turn=-128, end={"bow": 141})
        self.assertEqual((code, info["where"]), (1, "limbs.rod"))
        for word in ("turn -128도", "48도 넘음", "bow 141도", "61도 넘음"):
            self.assertIn(word, info["error"])
        self.assertNotIn("fold", info["error"].split("넘어 꺾였습니다:")[1])
        self.assertEqual(list(self.dir.glob("posed*")), [])

    def leaned(self, turns: dict, **limits) -> tuple[int, dict]:
        d = {**copy.deepcopy(BONES), "spans": [{"name": "stem", "bones": ["mid", "top"], "limits": limits}]}
        d["bones"][0]["joint"] = [0, 0, 0]
        self.write("bones.json", d)
        self.write("turns.json", {"format": "drawsmith.turns/1", "turns": turns})
        return self.pose(face=False)

    def test_stacked_bones_are_measured_together(self):
        """한 뼈만 돌리면 적은 각이 그대로, 둘로 나누면 합친 각이 나온다. 아래의 뼈가 돈 몫은 세지 않는다."""
        for turns, want in (({"mid": {"yaw": 20, "pitch": 35, "roll": -9}}, (20, 35, -9)), ({"mid": {"yaw": 12}, "top": {"yaw": 13}}, (25, 0, 0)),
                            ({"base": {"yaw": 70, "roll": 5}, "top": {"pitch": -14}}, (0, -14, 0)), ({"mid": {"pitch": 60}, "top": {"pitch": 45}}, (0, 105, 0)),
                            ({"mid": {"pitch": 90}}, (0, 90, 0))):
            code, info = self.leaned(turns)
            self.assertEqual(code, 0, info)
            for k, v in zip(("yaw", "pitch", "roll"), want):
                self.assertAlmostEqual(info["angles"]["stem"][k], v, delta=0.2, msg=(turns, k))

    def test_turn_split_over_stacked_bones_is_still_refused(self):
        """뼈마다는 작아도 합쳐 한도를 넘으면 멈춘다."""
        code, info = self.leaned({"mid": {"yaw": 25}, "top": {"yaw": 20}}, yaw=[-30, 30], pitch=[-30, 90])
        self.assertEqual((code, info["where"]), (1, "spans.stem"))
        self.assertIn("yaw 45도(한도 -30~30도, 15도 넘음)", info["error"])
        self.assertEqual(self.leaned({"mid": {"yaw": 15}, "top": {"yaw": 15}}, yaw=[-30, 30], pitch=[-30, 90])[0], 0)

    def test_turning_the_end_about_itself_counts_as_the_middle_part(self):
        """끝 마디의 이음매는 제 축으로 돌지 않는다. end로 돌려도 둘째 마디가 돈 것으로 세어 한도에 걸린다."""
        code, info = self.bent_rod(at=[1.0, 1.5, 0.9], pole=[0.5, 0, -1], end={"pitch": 120})
        self.assertEqual(code, 1)
        self.assertIn("turn", info["error"])

    def test_touch_finds_a_pose_inside_the_limits(self):
        """끝이 닿을 자리만 적으면 모든 이음매가 한도 안에 드는 자세를 찾는다."""
        goal = [0.75, 2.2, 0.55]
        code, info = self.bent_rod(touch={"at": goal, "face": [-1, 0, -0.4]}, pole=[1, -1, 0.3])
        self.assertEqual(code, 0, info)
        self.assertLess(np.linalg.norm(np.subtract(self.read("posed.json")["joints"]["e"], goal)), 0.08)
        for k, (low, high) in self.read("bones.json")["limbs"][0]["limits"].items():
            self.assertTrue(low <= info["angles"]["rod"][k] <= high, (k, info["angles"]))
        self.assertEqual(set(info["solved"]["rod"]), {"at", "pole", "turn", "end"})
        first = self.read("posed.json")["joints"]["e"]
        self.write("turns.json", {"format": "drawsmith.turns/1", "limbs": info["solved"]})
        self.assertEqual(self.pose(face=False)[0], 0)
        np.testing.assert_allclose(self.read("posed.json")["joints"]["e"], first, atol=2e-3)

    def test_branch_bends_joint_by_joint(self):
        """갈라진 가지 하나만 굽히면 그 끝이 셈한 자리로 가고, 뿌리 앞과 곁의 가지는 그대로다."""
        d = copy.deepcopy(BONES)
        branch = lambda z: [[0.1, 0, z], [0.2, 0, z], [0.3, 0, z], [0.4, 0, z]]
        d["digits"] = [{"name": n, "limb": "rod", "joints": branch(z), "face": [0, -1, 0]} for n, z in (("near", 0.1), ("far", -0.1))]
        self.write("bones.json", d)
        self.write("turns.json", {"format": "drawsmith.turns/1", "digits": {"near": {"bend": [40, 30, 0]}}})
        code, info = self.pose(face=False)
        self.assertEqual(code, 0, info)
        with np.load(self.dir / "posed.npz") as z:
            moved = np.linalg.norm(z["rod_V"] - self.rod, axis=1)
            tip = (self.rod[:, 0] > 2.75) & (self.rod[:, 2] > 0.09)
            self.assertLess(moved[self.rod[:, 0] < 2.3].max(), 1e-4)
            self.assertLess(moved[(self.rod[:, 0] > 2.75) & (self.rod[:, 2] < -0.09)].max(), 0.03)
            self.assertLess(z["rod_V"][tip][:, 1].mean(), self.rod[tip][:, 1].mean() - 0.12)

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
        self.assertEqual(bad(lambda d: d["limbs"][0].update(limits={"tilt": [0, 1]})), "limbs[0].limits")
        self.assertEqual(bad(lambda d: d["limbs"][0].update(fold=[1, 0])), "limbs[0]")
        for span, where in (({"name": "x", "bones": ["base", "top"]}, "spans[0]"), ({"name": "x", "bones": ["none"]}, "spans[0]"), ({"name": "rod", "bones": ["mid"]}, "spans[0]"),
                            ({"name": "x", "bones": ["mid"], "limits": {"bow": [0, 1]}}, "spans[0].limits")):
            self.assertEqual(bad(lambda d: d.update(spans=[span])), where)
        self.assertEqual(bad(lambda d: d.update(digits=[{"name": "x", "limb": "none", "joints": [[0, 0, 0]] * 4, "face": [1, 0, 0]}])), "digits[0]")
        for turn, where in (({"limbs": {"rod": {"at": [0, 0, 0], "pole": [0, 0, 1], "end": {"bow": 5}}}}, "limbs.rod.end"), ({"digits": {"none": {}}}, "digits.none"),
                            ({"limbs": {"rod": {"touch": {"at": [1, 1, 1]}, "pole": [0, 0, 1]}}}, "limbs")):
            self.write("turns.json", {"format": "drawsmith.turns/1", **turn})
            code, info = self.pose()
            self.assertEqual((code, info["where"]), (1, where))


if __name__ == "__main__":
    unittest.main()
