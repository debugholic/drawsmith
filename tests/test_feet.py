"""다시 지은 발 검사: 발의 크기에 맞춘 길이, 몸의 면에서 옛 발을 들어내고 새 발의 면을 잇기. engine/feet.js를 직접 부른다."""
from __future__ import annotations

import json
import re
import shutil
import subprocess
import unittest
from pathlib import Path

ENGINE = Path(__file__).resolve().parent.parent / "drawsmith" / "engine"


@unittest.skipUnless(shutil.which("node"), "node가 없음")
class FeetTest(unittest.TestCase):
    def js(self, code):
        src = (ENGINE / "feet.js").read_text(encoding="utf-8") + "\nconsole.log(JSON.stringify((() => {" + code + "})()));"
        out = subprocess.run(["node", "-"], input=src, capture_output=True, text=True, timeout=60)
        self.assertEqual(out.returncode, 0, out.stderr[-500:])
        return json.loads(out.stdout)

    def test_old_foot_leaves_with_its_fine_points(self):
        # 정점 0~3, 잘게 나눈 점 4(0과 1의 사이)와 5(2와 3의 사이). 0을 들어내면 4도 함께 나감
        got = self.js("""globalThis.MESH = {count: 4, total: 6, feet: {low: [0], T: Uint32Array.of(2, 3, 6)}}; globalThis.MUS = {fine: {P: [0, 1, 2, 3]}};
          return Array.from(feetTris(Uint32Array.of(0, 1, 2, 4, 1, 2, 5, 1, 2)));""")
        self.assertEqual(got, [5, 1, 2, 2, 3, 6])

    def test_body_without_feet_is_untouched(self):
        self.assertEqual(self.js("""globalThis.MESH = {}; const T = [0, 1, 2]; feetShape([]); return feetTris(T) === T;"""), True)

    def test_every_page_and_tool_joins_the_same_engine_files(self):
        root = ENGINE.parent.parent
        for f in (ENGINE / "run.js", root / "tools" / "poseeditor" / "build.py", root / "tools" / "poseeditor" / "build_form.py"):
            self.assertTrue(re.search(r"['\"]feet\.js['\"]", f.read_text(encoding="utf-8")), f.name)


if __name__ == "__main__":
    unittest.main()
