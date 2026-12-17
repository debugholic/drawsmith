"""골격·자세 입력 형식 검사 (t15, ARCHITECTURE.md D-03).

고정 데이터 `tests/fixtures/stick.*.json`은 형식 검사용 막대 골격이다. 체형 값이 아니다.
"""
from __future__ import annotations

import copy
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from drawsmith.io import files
from drawsmith.skeleton import schema
from drawsmith.skeleton.schema import SkeletonError

FIXTURES = Path(__file__).parent / "fixtures"
SKELETON = json.loads((FIXTURES / "stick.skeleton.json").read_text(encoding="utf-8"))
POSE = json.loads((FIXTURES / "stick.pose.json").read_text(encoding="utf-8"))


def skel(**edit):
    s = copy.deepcopy(SKELETON)
    for k, v in edit.items():
        s[k] = v
    return s


def where_of(fn, *args) -> str:
    try:
        fn(*args)
    except SkeletonError as exc:
        return exc.where
    raise AssertionError("SkeletonError가 나지 않았습니다.")


class SkeletonTest(unittest.TestCase):
    def setUp(self):
        self.sk = schema.parse_skeleton(copy.deepcopy(SKELETON))

    def test_fixture_reads(self):
        sk = self.sk
        self.assertEqual(sk.names[0], "root")
        self.assertEqual(sk.parents[:3], (-1, 0, 1))
        self.assertEqual(sk.chains["leg.left"], (6, 7, 8))
        pos = sk.rest_positions()
        np.testing.assert_allclose(pos[sk.index["top"]], [0, 6, 0])
        np.testing.assert_allclose(pos[sk.index["arm.left.c"]], [1, 3, 0])
        np.testing.assert_allclose(pos[sk.index["leg.left.c"]], [0.5, 0.5, 0])

    def test_frames_are_right_handed_orthonormal(self):
        for i, f in enumerate(self.sk.frames):
            np.testing.assert_allclose(f.T @ f, np.eye(3), atol=1e-12, err_msg=self.sk.names[i])
            self.assertAlmostEqual(np.linalg.det(f), 1.0, places=12)

    def test_frame_defaults_and_given_axes(self):
        sk = self.sk
        # bone 기본값: 자식 하나면 그 자식 방향
        np.testing.assert_allclose(sk.frames[sk.index["spine"]][:, 1], [0, 1, 0])
        # bone을 쓴 관절
        np.testing.assert_allclose(sk.frames[sk.index["arm.left.a"]][:, 1], [0, -1, 0])
        # flex_axis를 쓴 관절
        np.testing.assert_allclose(sk.frames[sk.index["leg.left.b"]][:, 0], [-1, 0, 0])
        # 끝 관절은 자기 direction
        np.testing.assert_allclose(sk.frames[sk.index["arm.left.c"]][:, 1], [0, -1, 0])

    def test_flex_axis_made_perpendicular(self):
        s = skel()
        s["joints"][4]["flex_axis"] = [1, 1, 0]
        f = schema.parse_skeleton(s).frames[4]
        self.assertAlmostEqual(float(np.dot(f[:, 0], f[:, 1])), 0.0, places=12)
        np.testing.assert_allclose(f[:, 0], [1, 0, 0], atol=1e-12)

    def test_body_file_reads_only_skeleton(self):
        body = {"skeleton": copy.deepcopy(SKELETON), "sections": {"anything": [1, 2]}, "ranges": "ignored"}
        self.assertEqual(schema.parse_body(body).names, self.sk.names)

    def test_errors_point_to_location(self):
        cases = []
        s = skel(format="drawsmith.skeleton/2"); cases.append((s, "skeleton.format"))
        s = skel(); s["joints"][3]["parent"] = "nope"; cases.append((s, "skeleton.joints[3].parent"))
        s = skel(); s["joints"][5]["parent"] = "arm.left.c"; cases.append((s, "skeleton.joints[5].parent"))
        s = skel(); s["joints"][2]["name"] = "spine"; cases.append((s, "skeleton.joints[2].name"))
        s = skel(); s["joints"][4]["length"] = 0; cases.append((s, "skeleton.joints[4].length"))
        s = skel(); s["joints"][4]["length"] = True; cases.append((s, "skeleton.joints[4].length"))
        s = skel(); s["joints"][4]["direction"] = [0, 0, 0]; cases.append((s, "skeleton.joints[4].direction"))
        s = skel(); s["joints"][4]["direction"] = [0, "1", 0]; cases.append((s, "skeleton.joints[4].direction"))
        s = skel(); s["joints"][4]["flex_axis"] = [0, 2, 0]; cases.append((s, "skeleton.joints[4].flex_axis"))
        s = skel(); s["joints"][4]["color"] = "red"; cases.append((s, "skeleton.joints[4].color"))
        s = skel(); del s["joints"][7]["parent"]; cases.append((s, "skeleton.joints[7].parent"))
        s = skel(); s["joints"][0]["parent"] = "x"; cases.append((s, "skeleton.joints[0].parent"))
        s = skel(); del s["joints"][0]["position"]; cases.append((s, "skeleton.joints[0].position"))
        s = skel(); s["joints"][1]["name"] = "a b"; cases.append((s, "skeleton.joints[1].name"))
        s = skel(joints=[]); cases.append((s, "skeleton.joints"))
        s = skel(); s["chains"]["leg.left"] = ["leg.left.a", "leg.left.c", "leg.left.b"]
        cases.append((s, 'skeleton.chains["leg.left"][1]'))
        s = skel(); s["chains"]["arm.left"][2] = "ghost"; cases.append((s, 'skeleton.chains["arm.left"][2]'))
        s = skel(); s["chains"]["arm.left"] = ["arm.left.a"]; cases.append((s, 'skeleton.chains["arm.left"]'))
        for data, where in cases:
            with self.subTest(where=where):
                self.assertEqual(where_of(schema.parse_body, {"skeleton": data}), where)
        self.assertEqual(where_of(schema.parse_body, {"bones": []}), "skeleton")
        self.assertEqual(where_of(schema.parse_body, []), "")


class PoseTest(unittest.TestCase):
    def setUp(self):
        self.sk = schema.parse_skeleton(copy.deepcopy(SKELETON))

    def pose(self, **edit):
        p = copy.deepcopy(POSE)
        for k, v in edit.items():
            if v is None:
                p.pop(k, None)
            else:
                p[k] = v
        return p

    def test_fixture_reads(self):
        p = schema.parse_pose(self.pose(), self.sk)
        self.assertEqual(p.curves[0].joints, (0, 1, 2))
        np.testing.assert_allclose(p.ik["leg.left"]["pole"], [0, 0, 1])
        self.assertEqual(p.rotations, {3: {"flex": 20.0, "abduct": 10.0}})
        self.assertEqual(p.overrides, {4: {"flex": 40.0}})
        self.assertEqual(p.camera, {"view": "front", "pitch": -5})
        self.assertEqual(p.reference["license"], "CC0")

    def test_minimal_pose(self):
        p = schema.parse_pose({"format": "drawsmith.pose/1"}, self.sk)
        self.assertEqual((p.curves, p.ik, p.rotations, p.overrides, p.camera, p.reference),
                         ((), {}, {}, {}, None, None))

    def test_curve_may_run_child_to_parent(self):
        p = self.pose(curves=[{"id": "c", "points": [[0, 6, 0], [0, 4, 0]], "joints": ["top", "spine", "root"]}])
        self.assertEqual(schema.parse_pose(p, self.sk).curves[0].joints, (2, 1, 0))

    def test_ik_root_may_sit_on_curve(self):
        p = self.pose(curves=[{"id": "c", "points": [[0, 4, 0], [0.5, 4, 0]], "joints": ["root", "leg.left.a"]}])
        schema.parse_pose(p, self.sk)

    def test_errors_point_to_location(self):
        line = POSE["curves"][0]

        def curve(**c):
            d = copy.deepcopy(line)
            d.update(c)
            return [d]

        cases = [
            (self.pose(format="drawsmith.pose/0"), "format"),
            (self.pose(extra=1), "extra"),
            (self.pose(curves={}), "curves"),
            (self.pose(curves=curve(joints=["root", "ghost"])), "curves[0].joints[1]"),
            (self.pose(curves=curve(joints=["root", "top"])), "curves[0].joints[1]"),
            (self.pose(curves=curve(points=[[0, 4, 0]])), "curves[0].points"),
            (self.pose(curves=curve(points=[[0, 4, 0], [0, 4, 0]])), "curves[0].points[1]"),
            (self.pose(curves=curve(points=[[0, 4, 0], [0, 5]])), "curves[0].points[1]"),
            (self.pose(curves=curve() + curve(id="other", joints=["spine"])), "curves[1].joints[0]"),
            (self.pose(curves=curve() + curve()), "curves[1].id"),
            (self.pose(ik={"leg.right": {"target": [0, 0, 0], "pole": [0, 0, 1]}}), 'ik["leg.right"]'),
            (self.pose(ik={"leg.left": {"target": [0, 0, 0]}}), 'ik["leg.left"].pole'),
            (self.pose(ik={"leg.left": {"target": [0, 0, 0], "pole": [0, 0, 0]}}), 'ik["leg.left"].pole'),
            (self.pose(ik={"leg.left": {"target": [0, 0, 0], "pole": [0, 0, 1], "hinge": 1}}), 'ik["leg.left"].hinge'),
            (self.pose(ik={"leg.left": {"target": [0, 0, 0], "pole": [0, 0, 1], "weight": 1}}),
             'ik["leg.left"].weight'),
            (self.pose(curves=curve(joints=["leg.left.a", "leg.left.b"])), 'ik["leg.left"]'),
            (self.pose(rotations={"arm.left.a": {"bend": 3}}), 'rotations["arm.left.a"].bend'),
            (self.pose(rotations={"arm.left.a": {"flex": "20"}}), 'rotations["arm.left.a"].flex'),
            (self.pose(rotations={"arm.left.a": {}}), 'rotations["arm.left.a"]'),
            (self.pose(overrides={"elbow": {"flex": 1}}), 'overrides["elbow"]'),
            (self.pose(camera={"view": "front", "pitch": 90}), "camera.pitch"),
            (self.pose(camera={"zoom": 2}), "camera.zoom"),
            (self.pose(reference={"source": "x"}), "reference.license"),
            (self.pose(reference={"source": "x", "license": "y", "frame": -1}), "reference.frame"),
            (self.pose(reference={"source": " ", "license": "y"}), "reference.source"),
        ]
        for data, where in cases:
            with self.subTest(where=where):
                self.assertEqual(where_of(schema.parse_pose, data, self.sk), where)

    def test_range_of_motion_not_limited(self):
        p = self.pose(rotations={"leg.left.b": {"flex": -170, "twist": 720}})
        self.assertEqual(schema.parse_pose(p, self.sk).rotations[7], {"flex": -170.0, "twist": 720.0})


class FilesTest(unittest.TestCase):
    def test_load_fixture_files(self):
        sk = files.load_skeleton(FIXTURES / "stick.skeleton.json")
        p = files.load_pose(FIXTURES / "stick.pose.json", sk)
        self.assertEqual(p.curves[0].id, "line")

    def test_body_file_and_errors(self):
        with tempfile.TemporaryDirectory() as d:
            body = Path(d) / "body.json"
            body.write_text(json.dumps({"skeleton": SKELETON, "sections": {}}), encoding="utf-8")
            self.assertEqual(files.load_skeleton(body).names[0], "root")
            bad = Path(d) / "bad.json"
            bad.write_text("{", encoding="utf-8")
            with self.assertRaisesRegex(SkeletonError, "JSON이 아닙니다"):
                files.load_skeleton(bad)
            with self.assertRaisesRegex(SkeletonError, "골격 파일이 없습니다"):
                files.load_skeleton(Path(d) / "none.json")
            with self.assertRaisesRegex(SkeletonError, "자세 파일이 없습니다"):
                files.load_pose(Path(d) / "none.json", files.load_skeleton(body))


if __name__ == "__main__":
    unittest.main()
