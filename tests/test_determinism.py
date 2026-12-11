"""결정성 검사 (스펙 AC-1, ARCHITECTURE.md D-06, D-11, D-13).

실행: python3 -m unittest -v   (저장소 루트에서)

확인하는 것
1. 같은 입력을 한 프로세스에서 두 번 그리면 픽셀이 비트 단위로 같다.
2. PYTHONHASHSEED가 다른 별도 프로세스에서 그려도 같은 결과가 나온다.
3. 선 ID 시드는 고정값이다. 시드 규칙이 바뀌면 모든 그림이 바뀌므로 여기서 막는다.
4. 선 난수는 선 ID와 패스 번호에만 달려 있다. 다른 선의 난수를 먼저 써도 영향이 없다.

픽셀 값 자체를 기준 이미지와 비교하는 일은 이미지 회귀 검사(t07) 몫이다.
"""
from __future__ import annotations

import hashlib
import os
import subprocess
import sys
import unittest
from pathlib import Path

import numpy as np

from drawsmith.core.ids import stroke_rng, stroke_seed
from drawsmith.render.fixture import FIXTURE_IDS, HEIGHT, WIDTH, fixture_strokes, render_fixture
from drawsmith.render.raster import InkCanvas

ROOT = Path(__file__).resolve().parent.parent

def digest(ink: np.ndarray) -> str:
    """배열의 모양, 자료형, 바이트를 함께 해시한다."""
    h = hashlib.sha256()
    h.update(f"{ink.shape}|{ink.dtype.str}|".encode())
    h.update(np.ascontiguousarray(ink).tobytes())
    return h.hexdigest()


class RenderDeterminismTest(unittest.TestCase):

    def test_fixture_draws_something(self):
        ink = render_fixture()
        self.assertGreater(np.count_nonzero(ink), 10_000, "고정 선 묶음이 거의 그려지지 않았습니다.")
        self.assertTrue(np.all((ink >= 0.0) & (ink <= 1.0)))

    def test_two_renders_are_bit_identical(self):
        a, b = render_fixture(), render_fixture()
        self.assertEqual(a.dtype, b.dtype)
        self.assertEqual(a.tobytes(), b.tobytes(), "같은 입력 2회 렌더의 픽셀이 다릅니다.")

    def test_canvas_and_rasterize_agree(self):
        canvas = InkCanvas(WIDTH, HEIGHT)
        for stroke in fixture_strokes():
            canvas.draw(*stroke)
        self.assertEqual(canvas.ink().tobytes(), render_fixture().tobytes())

    def test_separate_processes_with_different_hash_seeds(self):
        expected = digest(render_fixture())
        code = ("from drawsmith.render.fixture import render_fixture; "
                "from tests.test_determinism import digest; print(digest(render_fixture()))")
        for hash_seed in ("0", "1", "4242"):
            env = dict(os.environ, PYTHONHASHSEED=hash_seed, PYTHONPATH=str(ROOT))
            out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=env,
                                 capture_output=True, text=True, check=True)
            with self.subTest(PYTHONHASHSEED=hash_seed):
                self.assertEqual(out.stdout.strip(), expected)


class StrokeSeedTest(unittest.TestCase):

    PINNED = {
        ("line/arm.left.upper/outer/0", 0): 632946177234477162,
        ("line/arm.left.upper/outer/0", 1): 18130899309319450748,
        ("gesture/torso/action/0", 0): 9231720757832789919,
    }

    def test_seed_values_are_pinned(self):
        for (sid, pass_index), seed in self.PINNED.items():
            with self.subTest(stroke_id=sid, pass_index=pass_index):
                self.assertEqual(stroke_seed(sid, pass_index), seed)

    def test_same_id_gives_same_sequence(self):
        sid = FIXTURE_IDS[0]
        self.assertTrue(np.array_equal(stroke_rng(sid).random(64), stroke_rng(sid).random(64)))

    def test_id_and_pass_change_sequence(self):
        base = stroke_rng(FIXTURE_IDS[0]).random(8)
        self.assertFalse(np.array_equal(base, stroke_rng(FIXTURE_IDS[1]).random(8)))
        self.assertFalse(np.array_equal(base, stroke_rng(FIXTURE_IDS[0], 1).random(8)))

    def test_other_strokes_do_not_affect_sequence(self):
        sid = FIXTURE_IDS[5]
        alone = stroke_rng(sid).random(32)
        for other in FIXTURE_IDS:
            stroke_rng(other).random(1000)
        np.random.seed(123)
        np.random.random(1000)
        self.assertTrue(np.array_equal(alone, stroke_rng(sid).random(32)))

    def test_seed_is_same_in_other_process(self):
        sid = FIXTURE_IDS[3]
        code = f"from drawsmith.core.ids import stroke_seed; print(stroke_seed({sid!r}, 2))"
        env = dict(os.environ, PYTHONHASHSEED="99", PYTHONPATH=str(ROOT))
        out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=env,
                             capture_output=True, text=True, check=True)
        self.assertEqual(int(out.stdout.strip()), stroke_seed(sid, 2))


if __name__ == "__main__":
    unittest.main()
