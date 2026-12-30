"""다른 몸의 자세 편집기 쪽을 만든다. 뼈대는 build.py가 낸 pack.json을 쓰고, 몸은 같은 메시를 쓰는 자료(engine/form.js 참고)로 얹는다.

usage: python3 build_form.py <pack.json> <자료 폴더: mesh.json, form_이름.json…> <자세 묶음.json> -o <출력 폴더> [--title 이름]

자세 묶음: [{"name": 자세 이름, "pose": {몸 이름: drawsmith.pose/1 자세}}]. 첫 몸이 처음에 보인다.
"""
import argparse
import base64
import json
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
ENGINE = HERE.parent.parent / "drawsmith" / "engine"
PARTS = {"__SOLVER__": (ENGINE, ["solver.js"]),
         "__CHECKS__": (ENGINE, ["checks.js", "skin.js", "form.js", "feet.js", "muscle.js", "contact.js", "flesh.js", "shape.js", "head.js", "arms.js"]),
         "__APP__": (HERE, ["bodytex.js", "app.js", "headview.js", "sculpt.js", "formview.js"])}
REST_Y = [0, 0.4213, 0.9575, 2.0075, 2.5025, 3.2525]   # 뼈대의 몸통 관절 높이 (골반 0): 몸통 뼈를 다른 몸의 관절 사이로 옮기는 기준

ap = argparse.ArgumentParser(description="다른 몸의 자세 편집기")
ap.add_argument("pack")
ap.add_argument("forms")
ap.add_argument("poses")
ap.add_argument("-o", "--out", required=True)
ap.add_argument("--title", default="자세 편집기")
args = ap.parse_args()

pack, src, out = json.loads(Path(args.pack).read_text(encoding="utf-8")), Path(args.forms), Path(args.out)
out.mkdir(parents=True, exist_ok=True)
presets = json.loads(Path(args.poses).read_text(encoding="utf-8"))
keys = list(presets[0]["pose"])
count, forms = json.loads((src / "mesh.json").read_text(encoding="utf-8"))["count"], []
for key in keys:
    file = f"form_{key}.json"
    body = json.loads((src / file).read_text(encoding="utf-8"))
    sizes = {len(base64.b64decode(c["V"])) // 6 for c in body["cells"]}
    if sizes != {count}:
        raise SystemExit(f"{file}의 점이 {sorted(sizes)}개로 mesh.json의 {count}개와 다릅니다. 메시와 몸 자료를 한 번에 다시 지으십시오.")
    forms.append({"key": key, "name": body["name"], "file": file})
    shutil.copyfile(src / file, out / file)
shutil.copyfile(src / "mesh.json", out / "mesh.json")
data = {k: v for k, v in pack.items() if k not in ("format", "skeleton", "files", "start", "head", "hair", "expr")}
data["ranges"]["wrist"]["extension"] = max(96, data["ranges"]["wrist"]["extension"])   # 바닥을 짚고 몸무게를 실은 손목까지 (제힘으로 젖히는 70도보다 큼)
data["ranges"]["hip"]["flexion"] = max(140, data["ranges"]["hip"]["flexion"])   # 무릎을 굽힌 엉덩이. CDC Joint Range of Motion Study: 20~44세 여성 평균 134도
data["ranges"]["waist"] = {"flexion": 60, "extension": 80, "lateral_flexion": 35, "rotation": 15}   # 젖힘: 20~39세 여성의 허리만 평균 61.6도 (PMC2888885). 선 자세가 이미 -18~-20이라 그만큼 더함. 옆 기울기는 평균 26도, 편차 7도에서 유연한 쪽 (판단값)
data.update(restY=pack.get("restY", REST_Y), presets=presets, forms=forms)
page = (HERE / "page.html").read_text(encoding="utf-8").replace("<title>자세 편집기</title>", f"<title>{args.title}</title>").replace("<h1>자세 편집기</h1>", f"<h1>{args.title}</h1>")
for key, (folder, names) in PARTS.items():
    page = page.replace(key, "\n".join((folder / n).read_text(encoding="utf-8") for n in names))
(out / "index.html").write_text(page.replace("__DATA__", json.dumps(data, ensure_ascii=False).replace("<", "\\u003c")), encoding="utf-8")
print("→", out / "index.html")
