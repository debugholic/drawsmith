# Drawsmith

A headless, deterministic drawing tool meant to be driven by AI agents through commands and data files. It provides the tools (projection, skeleton math, 2D shapes and clipping, brush strokes, eraser, layers, measurement, rule-file evaluation); what to draw and in what order is up to the caller. No generative models: the same drawing file always produces the same pixels in the pinned render environment.

> Status: early development. M0 (deterministic line rasterizer, image regression) is done. M1 is in progress: the drawing file commands (`new`, `stroke`, `landmark`, `apply`) work. Other commands are not implemented yet and exit with code 3.

## 소개

Drawsmith는 AI가 명령과 데이터 파일로 쓰는 헤드리스 그림 도구입니다. 화가가 쓰는 그림 앱처럼 도구 기능만 갖고, 무엇을 어떤 순서로 그릴지는 쓰는 쪽이 정합니다. 생성형 AI를 쓰지 않고, 같은 그림 파일이면 고정 렌더 환경에서 픽셀 단위로 같은 그림을 냅니다.

- 골격 계산과 카메라 투영으로 관절의 화면 좌표, 깊이, 단축 비율을 구합니다.
- 2D 윤곽 도형, 폴리곤 클리핑, 브러시 선, 지우개, 레이어, 종이를 제공합니다.
- 그림은 선, 지우개 획, 기준점, 레이어로 된 그림 파일(JSON) 하나로 남습니다.
- 모든 선에는 ID가 있고, 넣을 때 붙인 출처를 조회할 수 있게 합니다.
- 자체 빛 엔진으로 입체 몸과 배경의 사진·명암 그림을 내고, 메시에 사람 살갗을 입힙니다.
- 측정과 규칙 파일 평가, 이미지 회귀 검사를 제공합니다. 체형, 자세, 규칙 값은 도구에 넣지 않습니다.

## 실행

```
pip install -r requirements.lock
python3 -m drawsmith.env        # 렌더 환경 확인
python3 -m drawsmith --help
python3 -m drawsmith regress    # 기준 이미지 회귀 검사
python3 -m drawsmith mass body.json pose.json masses.json --fit 1200 1650 -o masses.out.json   # 덩어리 바깥선
python3 -m drawsmith figure pack/ pose.json --muscle 2.2 --fat 0.85 --yaw 28 -o body.json   # 자세 → 입체 몸 (node 필요)
python3 -m drawsmith blend person.json -o head.json          # 생김새를 적은 파일 → 메시와 장면 항목 (D-36)
                                                              #   "on"에 기본 생김새 파일을 적으면 그 위에 이 사람의 차이만 얹음
python3 -m drawsmith blend person.json -o head.json --beside other.json   # 함께 나올 다른 생김새와 얼마나 다른지도 견줌
python3 -m drawsmith resize body.json --to build.json -o new.json   # 몸의 사본을 적어 둔 둘레에 맞춤. "ridges"는 길을 따라 힘줄과 뼈의 등을 세움 (D-37)
python3 -m drawsmith gauge new.json --with gauge.json --sheet look.png   # 기준에 견주어 재고 앞·옆·뒤 회색 그림 (D-37)
python3 -m drawsmith hold pack/ pose.json --with grip.json -o held.json   # 손이 자루를 감아쥐는 자세를 풂 (D-55)
python3 -m drawsmith nails new.json --with nails.json -o plates.json   # 손끝을 찾아 손톱을 얹음. 장면에 object로 놓는다 (D-39)
python3 -m drawsmith reface scene.json --with face.json -o child.json   # 장면에 있는 얼굴의 기준점을 옮김. 비례는 장면의 "warp"에 파일을 건다 (D-40, D-41)
python3 -m drawsmith sketch body.json line.json --add drawing.json --paper   # 입체 몸 → 그림 선
python3 -m drawsmith curve plan.json --add drawing.json   # 선 계획 → 선, 굽음 측정
python3 -m drawsmith regress drawings/ --baselines baselines/   # 그림 폴더 회귀 검사
python3 -m unittest
```

결정성은 `requirements.lock`에 적힌 환경(Python 3.14.6, numpy 2.4.6, Pillow 12.2.0, macOS arm64 또는 x86_64)에서만 보장합니다. 다른 환경에서는 픽셀이 조금 다를 수 있습니다.

## 빛과 살갗

`light`는 장면 파일을 읽어 빛을 계산합니다. 처음 한 번은 C++ 번역기로 엔진을 만듭니다(맥: `xcode-select --install`).

```json
{"format": "drawsmith.scene/1", "size": [900, 1200],
 "camera": {"at": [1.9, -3.4, 1.2], "look": [0.1, 0.1, 1.0], "view": 36},
 "sky": {"sun": [14, 215]},
 "things": [{"use": "ground", "material": "concrete", "area": [-30, 30, -30, 30]},
            {"use": "mesh", "file": "mesh.json", "skin": "tan",
             "cover": ["spine04", "spine05", "pelvis.*", "upperleg0*"]}]}
```

```
python3 -m drawsmith light scene.json -o photo.png --rays 8 --scale 0.5     # 거칠게 살피기
python3 -m drawsmith light scene.json -o tone.png --as tone                  # 명암만
python3 -m drawsmith light scene.json -o art.png --as drawing                # 그림: 색을 모으고 빛을 끊고 선을 긋기
# 벗은 몸을 그림으로: 장면 파일에 "drawing": {"form": 1, "fold": 1, "fine": 2} (D-31)
python3 -m drawsmith paint scene.json --style style.json -o painted.png      # 채색: 색과 붓 굵기는 화풍 파일의 "paint" (D-35)
python3 -m drawsmith paint scene.json --style style.json --zoom 2 -o big.png  # 두 배로 키운 종이에 가는 붓(pen, edge)의 획을 긋는다
python3 -m drawsmith touch painted.png --with touch.json -o final.png        # 칠한 그림 위에 덧그리기
python3 -m drawsmith paint scene.json --style style.json --save-cells v.npz -o painted.png   # 부분의 자리와 받은 빛을 남긴다
python3 -m drawsmith tidy line.json -o clean.json --jitter 0                 # 뽑은 선 정리: 잇고, 겹선을 빼고, 떨림을 편다 (D-43)
python3 -m drawsmith link clean.json --with line.link.json --cells cells.npz -o one.json   # 구간을 골라 윤곽마다 한 획으로 다시 긋기 (D-44)
python3 -m drawsmith touch --with wash.json --cells v.npz --scale 2 -o ink.png       # 빈 종이에 선과 번지는 물감으로 그리기 (D-43)
python3 -m drawsmith paint scene.json --style planes.json --save-cells v.npz -o painted.png   # 화풍에 "planes"가 있으면 면을 나누고 붓을 겹친다. 빛은 장면의 "lights" (D-47). 부분에 "tones"를 적으면 밝기를 손으로 고른 색의 단으로 옮긴다
python3 -m drawsmith paint scene.json --style planes.json --part 0.3,0.1,0.6,0.35 --scale 4 --like v.npz --save-cells f.npz -o face.png   # 한 부분만 크게, 온 그림과 같은 밝기로
python3 -m drawsmith touch face.png --with features.json --cells f.npz -o face-2.png   # 이목구비("features")와 머리카락 다발("lock"), 띠를 따라 난 짧은 털("fur"), 붓으로 놓는 큰 다발("clump"), 끝이 갈라지는 획("tuft"). 다른 얼굴에서 다듬은 손질은 "use"의 "fit"으로 기준점에 맞춰 옮기고, 반대쪽을 보는 얼굴에는 "mirror"를 함께 적는다. 견본 파일에 "of"를 적으면 눈 하나나 입만 옮긴다. 온 그림에는 "paste"로 놓는다 (D-48)
python3 -m drawsmith touch face.png --with relief.json --cells f.npz -o face-3.png     # 칠한 색 위에서 면을 가르고, 섞고, 형태를 감싸는 붓질 한 차례("relief"). {"do": "relief", "part": ["skin"], "look": {"even": 0.6, "splits": 5}}. "features"보다 먼저 적는다. 얼룩이 보이면 "even"을 올리고, 매끈하면 내린다 (D-54)
python3 -m drawsmith skins scene.json -o skins.png --try tan,fair,dark       # 살갗 견주기
```

- `tones`로 칠하는 부분은 화풍에 이렇게 적습니다. `steps`는 단의 자리와 모으는 몫, `calm`은 그늘의 경계를 펴는 길이(그림 폭의 천분율)입니다. 빛의 `over`는 더하지 않고 덮는 몫입니다. 머리카락처럼 결이 있는 부분에는 `"gloss": {"from": [-0.45, -0.8, 0.4], "tight": 26, "most": 0.55}`로 결에 걸리는 윤기를 더합니다(D-51).

  ```json
  "lights": {"lamp": {"power": 1.35}, "back": {"color": [236, 92, 54], "over": 0.75, "power": 2.6}},
  "parts": {"skin": {"tones": [[0, [26, 15, 12]], [0.5, [112, 73, 51]], [1, [200, 143, 104]]], "steps": {"mix": 0.6}, "calm": 4, "strokes": []}}
  ```

- `mesh.json`은 `body` 명령의 결과입니다. `cover`는 옷으로 덮을 뼈 이름이고, 살갗을 입힐 때 꼭 적습니다.
- 살갗은 `tan`, `fair`, `dark`, `young`, `old`가 있고 `{"like": "fair", "freckle": 3}`처럼 몇 값만 바꿀 수 있습니다.
- 얼굴 기준점 68개의 정점 번호(`marks`)를 주면 얼굴로 칠하고, 눈과 털을 붙일 수 있습니다: `"eyes": [{"center": [3.1, 3.6, 7.9], "radius": 1.56}, …]`, `"gaze": [9, 0]`, `"hair": {"beard": 1}`(1을 넘으면 길게 기른 수염).
- 머리카락은 `"locks": "locks.json"`으로 붙입니다. 다발 하나를 획 하나로 긋고, 바람과 물기는 같은 획에 더합니다(D-33).
- 카메라를 `{"mesh": "mesh.json"}`으로 적으면 `outline`이 낸 선과 같은 자리에 놓입니다.
- 배경은 `{"use": "building", "kind": "brick"}`(종류: `pink`, `brick`, `tower`, `ochre`), `{"use": "tree", "seed": 3, "at": [4, 6, 0]}`, `{"use": "car", "color": 2}`, `{"use": "lamps", "items": [[0, 5]]}`로 하나씩 놓거나, `{"use": "town"}`으로 동네 전체를 짓습니다. 동네는 카메라를 `[0, 0, 36]` 언저리에 두고 북쪽(+y)을 봅니다.
- `"night": 0.85`를 적으면 창과 가로등에 불이 켜집니다. 해는 `"sun": [-4, 276]`처럼 지평선 아래에 둡니다.
- 빛 그림은 같은 기계에서 같은 장면이면 픽셀이 같고, 칩이 다르면 조금 다를 수 있습니다.

### 사물

```json
{"format": "drawsmith.object/1", "unit": 0.01, "rest": true,
 "materials": {"glaze": {"color": [0.62, 0.6, 0.54], "rough": 0.22}},
 "parts": [{"make": "turn", "material": "glaze", "line": [[0, 1], [3.7, 1.3], [3.9, 9.4], [4.2, 9.2], [4.1, 0.6], [0, 0.4]]},
           {"make": "tube", "material": "glaze", "path": [[4, 0, 8], [7, 0, 6], [4, 0, 2.4]], "size": [[0, 1.6, 1.1]]}]}
```

- 장면의 `things`에 `{"use": "object", "file": "cup.json", "at": [0, 0, 0], "turn": 30}`으로 놓습니다(D-38).
- 짓는 법은 일곱입니다: `turn`(옆모습 선을 돌림), `tube`(굵기가 변하는 관), `sheet`(얇은 판), `box`(모서리를 굴린 상자), `gather`(쥐거나 묶은 자리로 모인 천의 주름), `flow`(바람과 무게에 흐르는 천과 다발), `loft`(칼날과 자루처럼 단면이 변하는 덩어리). 부분마다 하나씩 골라 조합합니다.
- 색의 바뀜은 `tint`, 봉우리는 `ribs`, 고르지 않은 겉은 `dent`로 더합니다. 항목의 뜻은 `drawsmith/light/object.py` 머리글에 있습니다.
- `line`과 `path`에 같은 점을 두 번 적으면 거기서 꺾입니다.
- `flow`는 천이 지나는 가로줄(`rows`)을 위에서 아래로 셋 안팎 적으면 그 사이를 이어 흐르게 하고, 그 위에 주름을 얹습니다. 자락의 길이는 `hem`, 갈라진 끝은 `tips`, 가로로 감는 천은 `around`입니다.
- 이미 입힌 옷의 한쪽을 걷어 내고 흐르는 천으로 바꾸려면 장면에 `"cut": [{"part": "coat.skirt", "at": [0, 0, 1.0], "off": [0, 0, -1]}]`을 적습니다. `at`에서 `off` 쪽이 잘리고, 두 항목이 없으면 그 부분을 모두 걷습니다.
- 따로 지은 머리와 몸을 이으려면 장면에 `"weld": [{"part": "clay", "onto": "neck", "from": 1.545, "to": 1.58}]`을 적습니다. `clay`의 아래 끝이 `neck`의 겉에 붙고, `from`과 `to`(높이, m) 사이에서 제 모양으로 돌아갑니다. `neck`의 윗부분은 `cut`으로 걷습니다 (D-50).

### 머리카락

```json
{"format": "drawsmith.locks/1", "center": [0, 171.5, 0.8],
 "line": [[0, 14], [40, 11], [55, -13], [70, -40], [90, -20], [115, -54], [180, -62]],
 "strokes": [{"path": [[12, 20, 0], [-7, 30, 2.8], [-33, 6, 1.9], [-33, -15, 0.6]], "wide": 1.3, "tight": 1.4},
             {"path": [[85, 10, 0], [87, 8, 0.3], [89, 5, 0.3]], "fill": 0.8, "both": true}],
 "wind": [0, 0, 0], "wet": 0}
```

- 획의 점은 `[옆으로 돈 각, 위로 오른 각, 살에서 뜬 높이(cm)]`입니다. 각은 `center`(메시 좌표)에서 재고, 옆 0은 앞, 90은 몸의 왼쪽, 위 90은 꼭대기입니다. 뿌리에서 끝까지 적습니다.
- 모양은 뿌리의 높이에서 나옵니다. 가르마는 양쪽 획의 뿌리를 붙여 놓고 반대로 넘기면 생깁니다. 바싹 친 옆은 짧은 획과 작은 `fill`로, 긴 머리는 머리를 감싸는 길 뒤에 `hang`(제 무게로 늘어지는 길이 cm)을 붙여 적습니다. 정수리 획의 높이를 2~3.5cm로 올리면 볼륨이 살고, `wave`(cm)를 적으면 굵은 물결이 집니다.
- 긴 앞머리를 가슴 앞으로 내리려면 획에 `fore`(1cm 내려갈 때 앞으로 가는 cm, 음수면 뒤로)를 적습니다. 짧은 앞머리를 낼 때는 옆머리까지 길이를 조금씩 늘린 획을 사이에 두고 뜬 높이를 맞추어야 붙인 듯 보이지 않습니다.
- 묶은 머리는 `"ties": [{"at": [180, 48, 1], "out": [180, 30], "tail": 38}]`로 매듭을 두고, 묶을 획에 `"tie": 1`(매듭의 차례)을 적습니다. `roll`(cm)을 적으면 꼬리를 말아 올리고, `wide`, `full`, `bend`는 조인 굵기, 꼬리의 굵기, 꺾이는 거리입니다.
- 짧거나 중간 길이의 머리는 획을 긋지 않고 **흐름의 값만** 적어도 됩니다(D-52). `strokes`는 비우거나, 구레나룻처럼 따로 둘 몇 가닥만 적습니다.

```json
"flow": {"from": [165, 62], "ways": [{"at": [-5, 28], "to": [-1, 0, 0], "pull": 1.5}],
         "size": [[0, 16, 4.4, 2.1], [0, 45, 7, 2], [90, 5, 2.4, 0.8], [180, -35, 2.4, 0.9]]}
```

  `from`은 가마의 자리, `ways`는 가마와 다르게 쓸리는 자리(`at` 자리, `to` 쓸리는 쪽(장면 좌표), `pull` 세기, `reach` 미치는 넓이(도), `both` 양쪽), `size`는 몇 자리의 `[옆, 위, 길이 cm, 뜬 높이 cm]`이고 그 사이는 저절로 이어집니다. `fall`은 옆과 뒤가 아래로 처지는 세기, `gap`은 획 사이의 간격(도)입니다. 어깨에 닿는 머리는 여전히 획과 `hang`으로 적습니다.
- 수염은 같은 형식의 파일을 하나 더 적습니다(D-53). `line`이 아래 끝, `under`(같은 꼴)가 위 끝이고, 입술처럼 비울 자리는 `"holes": [[옆, 위, 옆 반폭, 위 반폭]]`(도)으로 적습니다. `size`의 다섯째 값은 그 자리의 털이 살을 벗어나 늘어지는 길이(cm)입니다. 장면에서는 `"locks": [머리, 수염]`처럼 목록으로 함께 심습니다.
- `wind`는 바람이 부는 쪽과 세기(장면 좌표), `wet`은 젖은 정도(0~1), 획의 `curl`은 감기는 반지름(cm)입니다. 이마 선이 가발처럼 끊겨 보이면 `sparse`(선에서 숱이 다 차는 데까지의 cm, 기본 0.7)를 1.5~2로 올립니다.
- 그림으로 칠할 머리는 `"solid": 7`(1㎠에 난 수)을 적어 부피가 있는 뾰족한 가닥을 심고, `density`는 잔머리만 남도록 3쯤으로 낮춥니다(D-51). `broad`는 가닥의 반폭(cm), `full`은 두께의 비율입니다. 큰 덩어리가 보이게 하려면 `bundles`를 `[[3, 1, 0.17], [1.5, 1, 0.12], [0.7, 0.7, 0.05]]`처럼 크게 잡습니다. 재질은 `tress0`~`tress3`이라 화풍에서는 `"tress*"`로 고릅니다.
- 뒤로 넘긴 머리에서 이마로 떨어지는 몇 가닥처럼 둘레와 맞서는 획에는 `"alone": 1`을 적습니다. 이런 획은 서넛만, 뿌리의 높이를 달리해 둡니다. 줄지어 두면 머리띠처럼 보입니다. 앞, 옆, 뒤를 회색으로 먼저 봅니다.

## 자세

몸과 따로 지은 얼굴을 같은 뼈로 함께 돌립니다. 돌린 뒤 얼굴 둘레가 지은 모양에서 벗어났으면 그림을 뽑기 전에 멈추고, 몇 mm 벗어났는지 알려 줍니다(D-34).

```
python3 -m drawsmith pose bones.json turns.json --body body.json --face face.json -o posed
```

`posed.json`·`posed.npz`(몸), `posed.face.json`·`posed.mesh.json`(얼굴)이 나옵니다. 몸은 `wear --on`에, 얼굴은 장면의 `things`에 그대로 씁니다.

- 뼈 파일(`drawsmith.bones/1`): `bones`(이름, 부모, 도는 자리), `stack`(몸통을 높이로 나누는 자리), `limbs`(뻗은 것의 관절과 살의 번호), `parts`(얼굴이 붙는 뼈, 둘레의 낮은 점과 뒤쪽 점, `ease`, `check`).
- 돌림 파일(`drawsmith.turns/1`): `turns`에 뼈마다 `yaw`, `pitch`, `roll`(도), `limbs`에 끝이 닿을 자리 `at`과 가운데가 향할 쪽 `pole`.
- `둘레의 살이 뼈에서 … 벗어났습니다`가 나오면 `parts`의 `ease`를 더 아래로 내립니다.

사람이 할 수 없는 각으로 꺾인 자세는 내지 않습니다(D-57). `limbs`마다 가운데가 접히는 쪽 `fold`, 끝이 숙이는 쪽 `face`, 이음매의 한도 `limits`(도)를 뼈 파일에 적어 둡니다. 넘으면 `이음매가 한도를 넘어 꺾였습니다: bow 141도(한도 -70~80도, 61도 넘음)`처럼 알리고 멈춥니다.

```json
{"name": "right", "on": "chest", "bones": ["…"], "joints": ["…"], "labels": [12, 13, 14], "fold": [0, 0, 1], "face": [1, 0, 0],
 "limits": {"roll": [-90, 90], "fold": [0, 150], "turn": [-80, 80], "bow": [-70, 80], "side": [-30, 20]}}
```

- 몸통이나 고개처럼 이어진 뼈 여럿이 함께 도는 곳은 뼈 파일의 `spans`에 적습니다: `{"name": "trunk", "bones": ["waist", "chest"], "limits": {"yaw": [-30, 30], "pitch": [-30, 90], "roll": [-30, 30]}}`. 뼈마다가 아니라 모두 더해 돈 각을 재므로, 여러 뼈에 나누어 적어도 한도를 넘으면 `yaw 45도(한도 -30~30도, 15도 넘음)`처럼 멈춥니다. `pitch`는 앞으로 숙이는 쪽이 양수입니다.
- 각을 손으로 맞추기 어려우면 돌림 파일에 `at` 대신 닿을 자리만 적습니다: `"right": {"touch": {"at": [-0.06, 5.99, 0.17], "face": [0.66, -0.1, -0.75], "away": [[0.22, 5.98, 0, 0.44]]}, "pole": [-0.75, -0.8, 0.5]}`. `face`는 끝이 볼 쪽, `away`는 피할 공(가운데와 반지름)입니다. 한도 안에서 푼 값이 보고(`--json`)의 `solved`에 나오니, 돌림 파일에 옮겨 적고 손봅니다.
- 끝의 각은 `"end": {"bow": 20, "side": -10}`처럼 숙임과 기울기로 적습니다. 잰 각은 보고의 `angles`에 있습니다.
- 손가락처럼 갈라진 가지는 뼈 파일의 `digits`에 마디 자리와 굽는 쪽을, 돌림 파일의 `digits`에 `"right.index": {"bend": [26, 34, 18], "spread": 6}`처럼 마디마다의 각을 적습니다.

## 옷

옷 파일 하나로 옷본, 바느질, 물 빠짐까지 정하고 `wear`로 몸에 입힙니다. 몸 파일에는 관절 자리(`joints`)가 있어야 하고, 어느 관절에 두르는지는 옷 파일의 `rig`가 가리키는 두르기 파일이 정합니다.

```
python3 -m drawsmith wear jeans.json --on body.json -o jeans.npz
python3 -m drawsmith wear tee.json --on body.json --over jeans.npz -o tee.npz      # 청바지 위에 겹쳐 입기
```

자세를 바꾼 몸에는 선 몸에 입힌 옷을 옮겨 입힙니다. `--still`이면 옮기기만 하고, 없으면 옮긴 자리에서 천 셈을 이어 합니다.

```
python3 -m drawsmith wear tee.json --on posed.json --from tee.npz --was body.json --over jeans-posed.npz -o tee-posed.npz
```

장면에는 `{"use": "garment", "file": "jeans.npz"}`로 놓습니다. 맨 나중에 입힌 옷에 `"body": "재질 이름"`을 적으면 같은 자세의 몸도 함께 놓입니다. 재질은 `materials`에서 `"jeans.fabric"`처럼 이름을 붙여 바꿉니다.

- 옷 파일의 틀: `rig`(두르기 파일), `fabric`(`denim`, `jersey`, `poplin`, `leather`), `panels`(조각), `seams`(이을 가장자리), `hold`(뻣뻣한 단), `ridges`(도톰한 솔기와 시보리), `stitches`(박음 줄), `patches`(주머니처럼 덧댄 천), `studs`(단추와 리벳), `cuffs`(접은 밑단), `wear`(입어서 변한 모양).
- 두르는 방식(`on`)은 넷입니다: `fork`(두 갈래), `trunk`(몸통), `tube`(뻗은 것 하나), `coil`(기둥에 감는 긴 천). 감는 천은 `wind`에 바퀴 수(`turns`)와 모아 쥔 높이(`gather`)를 적으면 제 무게로 내려앉아 겹칩니다. 겉옷까지 겹쳐 입힐 때는 `--over`로 안쪽부터 차례로 입힙니다.
- 몸을 뚫거나, 너무 당기거나, 바지통에 세로 주름이 서거나, 밑단에 천이 쌓이면 `주의:`로 알려 줍니다.

그림을 뽑기 전에 `fit`으로 입힌 옷을 재고, 틀린 자리는 입힌 채로 표시해 옷본에 되옮깁니다(D-46). 새 옷본으로 다시 입혀 다시 재기를, 틀린 것이 없을 때까지 되풀이합니다.

```
python3 -m drawsmith fit jacket.json --worn jacket.npz --on body.json --with checks.json                       # 재기만
python3 -m drawsmith fit jacket.json --worn jacket.npz --on body.json --with checks.json --mark jacket2.json   # 옷본까지 고치기
```

```json
{"format": "drawsmith.fit/1", "items": [
  {"do": "level", "max": 5, "why": "주머니 입구는 땅과 나란하다"},
  {"do": "upright", "along": ["front.zip"], "from": 0.92, "to": 1.42, "max": 6, "even": 0.035, "apart": [[0.9, 0.08], [1.42, 0.14]]},
  {"do": "drop", "along": "front.neck", "end": "front.zip", "min": 0.075, "max": 0.11},
  {"do": "around", "along": ["back.neck"], "up": 0.02, "max": 0.02, "behind": true},
  {"do": "flat", "along": ["front.hem", "back.hem"], "max": 0.02},
  {"do": "ease", "panels": ["front", "back"], "open": "front.zip", "at": [1.2], "min": 0.03, "max": 0.32},
  {"do": "clear", "max": 0.008, "why": "살이나 신발이 천을 뚫었다"}
]}
```

- 틀린 것이 있으면 종료 코드가 1이고, 적어 둔 `why`를 함께 보여 줍니다.
- `clear`는 살과, `--over`로 준 신발이 천을 뚫은 깊이를 잽니다. 소매 끝과 손, 밑단과 신발은 옷마다 꼭 잽니다.
- 단추를 푼 앞자락은 옷 파일의 `hold`에 `{"panel": "front", "along": "zip", "apart": [[0.8, 0.09], [1.4, 0.14]]}`처럼 높이마다의 너비를 적습니다. 입히는 동안 그 너비로 매만졌다가 놓습니다.
- 거의 맞은 옷은 `--part 0.5`로 절반씩 옮깁니다. 열린 앞자락은 조금만 지나쳐도 크게 움직입니다.

입힌 옷은 `tailor`로 손질합니다. 손질 파일의 `steps`를 적힌 차례대로 합니다.

```
python3 -m drawsmith tailor jeans.npz --with worn.json --on body.json --over shoes.npz -o jeans-worn.npz
```

```json
{"format": "drawsmith.tailor/1", "rig": "rig.json", "steps": [
  {"do": "crease", "tubes": [{"panels": ["front", "back"], "along": ["hip", "knee", "ankle"], "acts": [{"flex": [88, -85], "held": [{"along": [0.25, 0.77], "around": [270, 33]}, {"along": [0.96, 1.02], "around": [90, 55]}], "pull": {"by": [-0.01, 0.016, -0.01], "wide": 0.024}, "times": 5, "vary": 9}, {"flex": [48, -60], "weight": 0.3}, {"flex": [7, -5], "bunch": 0.06}]}], "stiff": 0.25, "thick": 0.0075, "fold": 0.019, "straight": 0.035, "wide": 0.0045},
  {"do": "hang", "held": 0.93, "free": 0.82, "girth": [[0.13, 0.49], [0.44, 0.52], [0.8, 0.69]], "extra": [[0.09, 0], [0.13, 0.03], [0.5, 0.045], [0.66, 0]]},
  {"do": "fade", "areas": [{"panel": "front", "high": [[0.3, 0], [0.5, 0.5], [0.7, 0.6], [0.8, 0]], "across": [[0, 0], [0.5, 1], [1, 0]]}], "folds": {"high": [[0.1, 0.5], [0.8, 1]]}}
]}
```

- `crease`: 옷을 입고 움직인 자국입니다. 통(`tubes`)을 이루는 조각과 그 속의 관절(`along`)을 적고, `acts`에 굽힌 각을 적습니다. 앉고 걷고 선 자세에서 천이 접히는 자리를 셈해 남깁니다. 고양이수염을 손으로 긋지 않습니다. `held`는 앉을 때 깔리거나 팽팽해져 천이 붙들리는 자리, `pull`은 솔기가 모이는 점이 끌려가는 만큼입니다. `times`와 `vary`로 조금씩 다르게 거듭 굽히면 옅은 자국이 여럿 겹칩니다. 천이 두껍고 뻣뻣할수록 `stiff`, `thick`, `fold`, `straight`, `wide`를 키웁니다. 여러 겹이라 접히지 않는 자리는 `layered`에 적습니다.
- `hang`: 붙든 높이(`held`) 아래를 제 무게로 다시 늘어뜨립니다. 얹힐 신발은 `--over`로 줍니다. `firm`에 옆솔기(`along`)를 적으면 솔기가 곧게 떨어지고, `folded`에 밑단을 적으면 접어 올린 단이 둥글게만 휩니다.
- `fade`: 넓은 바램(`areas`), 접힌 등의 닳음(`folds`), 실마다 다른 결(`grain`), 솔기를 따라 가늘게 닳은 줄(`seams`)입니다. `folds`에도 `across`를 적어 옆솔기 앞에서 옅어지게 합니다. 자리는 조각의 (안쪽 0 ~ 바깥쪽 1, 높이 m)로 적습니다.
- `turn`: 단추를 푼 앞자락(`along`)의 위쪽을 `from`부터 위로 갈수록 넓게, 맨 위에서 `wide`(m)만큼 밖으로 말아 젖힙니다. `collar`보다 먼저 적습니다.
- `collar`: 앞이 열린 목둘레(`along`)에 한 장으로 접히는 깃을 답니다. `stand`는 서는 높이, `leaf`는 접혀 내려오는 길이(m)입니다.
- `band`: 앞이 열린 목둘레(`along`)에 얇은 골지 띠를 두릅니다. `high`는 띠의 폭(m)입니다.
- `strip`: 앞섶의 깃이나 어깨끈처럼 두께가 있는 띠를 옷 위에 얹어 박습니다. 이어진 가장자리(`along`)나 세 자리 값의 길(`path`) 가운데 하나와 폭 `wide`(m), 새 재질의 이름 `material`을 적습니다. 나중에 적은 띠가 위에 놓입니다.
- `placket`: 옷본의 트인 가장자리(`slit`)에 두 겹 앞트임과 단추를 답니다. `low`는 아래 끝, `buttons`는 단추의 높이(m), `open`은 위에서부터 푼 단추의 수입니다. `band`보다 먼저 적으면 띠가 앞트임 끝까지 이어집니다.
- `tuck`: `--over`로 준 바지의 허리 끝선(`into`) 속으로 윗옷을 넣고, 그 위로 살짝 부풀립니다. 바지를 먼저 손질하고, 윗옷을 그 위에서 손질합니다.
- `core`: 닳은 모서리와 접힌 등에 가죽 속의 색을 비춥니다. 겉은 `skin`, 속은 `core`입니다.
- `press`: `gear`로 지은 띠(`gear`에 그 파일)가 지나는 자리를 `deep`(m)만큼 조이고 곁을 `puff`만큼 부풀립니다. 띠마다 다르게 하려면 `bands`에 적습니다.
- `stuff`: 바짓단을 장화(`into`)의 목 안에 넣습니다. `top`보다 낮은 천만 움직이고, `extra`(m)만큼 남겨 목 위에 걸칩니다.
- 접힘이 지나치면 `crease`에 `share`를 0~1로 적습니다. 자리는 그대로 두고 깊이만 덥니다.

몸에 차고 신는 것은 `gear`가 몸과 옷의 굵기를 재어 짓습니다. 나온 사물 파일은 장면에 `object`로 놓습니다.

```
python3 -m drawsmith gear belt.gear.json --on body.json --over shirt.npz --over jeans.npz -o belt.json
```

```json
{"format": "drawsmith.gear/1", "rig": "rig.json", "materials": {"belt": {"color": [0.05, 0.03, 0.02]}, "brass": {"color": [0.5, 0.36, 0.15]}}, "parts": [
  {"make": "band", "name": "belt", "material": "belt", "at": [0, 0, 107], "wide": 4, "thick": 0.36, "sink": 0.3, "buckle": {"angle": 3, "material": "brass", "hole": "belt", "tail": 15.5, "holes": [3.65, 8.65], "keeper": 6.1}},
  {"make": "boot", "material": "belt", "joints": {"above": "knee.left", "hinge": "ankle.left", "heel": "heel.left", "toe": "toe.left", "ball": ["ball_big.left", "ball_small.left"]}, "high": 46}
]}
```

- `make`는 `band`(띠와 버클), `put`(다른 사물 파일 놓기), `hang`(띠에 매다는 끈), `guard`(팔 보호대), `boot`(장화)입니다. 길이는 cm이고 항목의 뜻은 `drawsmith/cloth/gear.py`와 `boot.py` 머리글에 있습니다.
- 순서는 바지와 윗옷 입히기 → `gear` → `tailor`의 `press`와 `stuff`입니다. 띠는 아직 누르지 않은 옷 위에서 재야 하고, 이미 누른 옷에서 재면 천과 겹쳐 얼룩집니다.
- 팔을 든 자세로 옮길 때는 `wear --from --was`에 `--still`을 붙이지 않습니다. 천을 다시 늘어뜨려야 소매 둘레와 어깨가 계단지지 않습니다.

## 문서

- [스펙](docs/Specs-Drawsmith.md)
- [아키텍처](ARCHITECTURE.md)
- [할 일](docs/todo.md)
- [스파이크 기록](docs/spikes/)
- [강평 기록](docs/critiques/)
- [크로키 시제품](archive/croquis-prototype/): 엔진 이전의 2D 시제품과 회차별 시트

## 라이선스

- 코드와 문서: [MIT](LICENSE)
- 번들 폰트 Noto Sans KR: [SIL Open Font License 1.1](data/fonts/OFL.txt)
