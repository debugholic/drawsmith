# Architecture Index
> Last updated: 2026-12-16 | Spec version: v3.0.0 | 상태: 확정 (도구와 아트 담당 스킬 경계, 2026-12-14 승인). D-18 ~ D-19는 예정 (v3.0.0 채색 일러스트, 설계 전), D-20·D-21·D-22·D-23은 확정

## Overview
Drawsmith는 AI가 명령과 데이터 파일로 쓰는 헤드리스 그림 도구다. 사람 화가의 프로크리에이트처럼 도구 기능만 갖고, 무엇을 어떤 순서로 그릴지는 쓰는 쪽(아트 담당 스킬)이 정한다. 도구가 하는 일은 골격 계산(순운동학, 곡선 위 배치, 두 마디 IK)과 카메라 투영, 2D 윤곽 도형과 폴리곤 클리핑, 브러시 선과 지우개, 레이어와 종이, 측정과 규칙 파일 평가, 출처 조회, 이미지 회귀다. 그림은 "선 + 지우개 획 + 기준점 + 레이어"로 된 그림 파일로 남고, 도구는 이 파일을 고정 렌더 환경에서 언제든 같은 픽셀로 다시 그린다. 체형, 자세, 인체 규칙, 그리는 순서는 도구에 넣지 않는다. 3D 표면 모델(메시, SDF)은 만들지 않는다. 기술 스택은 Python 3.14, numpy, Pillow이고, Pillow는 이미지 입출력과 글자 렌더링에만 쓴다.

---

## 도구와 아트 담당 스킬의 경계 (2026-12-14)
| 구분 | 도구 (이 저장소) | 아트 담당 스킬 (스킬 폴더) |
|---|---|---|
| 골격 | 골격·자세 입력 형식, 계산 명령 | 체형 파일(뼈 길이, 단면 굵기 표, 분절 질량 비율), 자세 파일 |
| 2D | 도형, 클리핑, 브러시, 지우개, 레이어 | 동세 → 구조 → 윤곽 → 선 순서, 덩어리 모양, 선 강약, 가림 판단 |
| 검사 | 측정 연산, 규칙 파일 평가, 리포트 | 규칙 파일(R-001 ~), 기준값, 강평 → 규칙 |
| 회귀 | 지정 폴더의 그림 파일을 다시 렌더해 비교 | 완성 그림 파일과 기준 이미지 |

- 스킬은 도구 명령만으로 그린다. 픽셀을 직접 만들지 않는다 (스펙 제약).
- 도구 저장소의 데이터는 번들 폰트와 테스트용 고정 데이터뿐이다 (스펙 AC "도구 저장소 전체").

---

## 핵심 결정 (Decisions)

### D-01 덩어리: 투영된 관절 위의 2D 도형, 모양은 스킬이 정함 (2026-12-14 변경)
| 선택지 | 장점 | 단점 |
|---|---|---|
| A. 3D SDF + 광선 행진 (2026-12-10 결정) | 가림·단축이 계산으로 정확함 | 3D 모델링을 도구 안에서 하는 셈. 마네킹처럼 읽힘, 느림(SP-6 8.5초), 국소성 어려움(SP-3) |
| **B. 3D 관절 + 시점 → 2D 도형** | 화가가 3D 구조를 종이에 2D로 잡는 방식과 같음. 빠름(SP-7 0.84초). 도형이 부위별이라 국소성이 쉬움 | 가림, 단축, 몸통 연결을 2D에서 직접 풀어야 함 |
| C. 전부 2D (시제품) | 단순 | 강평 근본 원인 |

**결정: B** (2026-12-11). 2026-12-14부터 B의 몫을 나눈다.
- 도구: 투영된 점, 깊이, 단축 비율을 계산하고, 중심선(두 점 또는 곡선)과 위치별 좌·우 굵기 표를 받아 윤곽 폴리곤을 만든다 (`drawsmith shape`).
- 도형 파일 `drawsmith.shape/1` (`geometry/shape2d.py`, t32): 도형마다 `id`, `axis`(픽셀 좌표 점 2개 이상. 3개 이상이면 구심 Catmull-Rom), `widths`(`[t, a, b]` 또는 `[t, w]` 행, t는 축 길이 비율, a·b는 축 진행 방향 왼쪽·오른쪽 거리 px), `caps`(`round`, `flat`, 볼록 길이 px). 굵기 열에는 left/right 이름을 쓰지 않는다 (D-02, 데이터의 left/right는 인물 기준). 행 사이는 PCHIP으로 이어 넘치지 않는다. 축 표본 간격 2 px, 윤곽 점은 1/1024 px. 굵기가 축 곡률 반경보다 커서 윤곽이 접히면 경고를 낸다. 출력은 폴리곤 파일 `drawsmith.polygons/1`(`{id, points}` 목록)이다.
- 스킬: 어느 부위에 어떤 굵기 표를 쓸지, 시점에 따라 어느 굵기를 보일지, 흉곽·허리·골반을 어떻게 이을지, 관절 접힘을 어떻게 그릴지 정한다. 허리처럼 둘을 잇는 도형도 스킬이 중심선 곡선과 굵기 표로 만든다.
- 3D 모델링은 도구 밖이다. 모델링 도구가 생기면 골격·자세 입력 형식(D-03)으로 내보내고, 도구는 읽기만 한다.

### D-02 좌표계와 좌우
- 인물 기준 오른손 좌표계를 쓴다. `+y`는 위, `+z`는 인물이 바라보는 앞, `+x`는 **인물의 왼쪽**이다.
- 3D 단위는 입력 골격의 단위를 그대로 쓴다. 스킬의 체형 파일은 머리 길이(H)를 쓰고, 지면은 `y = 0`이다.
- `left`/`right`는 데이터, 라벨, 리포트 어디서나 인물 기준이다. 화면 기준 좌우는 카메라 모듈 안에서만 계산한다.
- 그림 파일의 2D 좌표는 픽셀 단위(x 오른쪽, y 아래)다. 카메라의 `to_pixels`가 투영 좌표를 이 좌표로 바꾼다.

### D-03 골격·자세 입력과 계산 명령 (2026-12-14 변경)
- 도구는 골격 입력과 자세 입력의 **형식**과 **계산 방법**만 갖는다. 실제 값은 스킬 파일에 있다.
- 골격 입력: 관절 계층(부모, 이름), 뼈 길이, 기준 방향. 스킬의 체형 파일은 `skeleton` 객체에 이것을 두고, 도구는 그 객체만 읽는다. 단면 굵기 표 같은 나머지 키는 도구가 읽지 않는다.
- 관절 회전은 해부학 축 이름(`flex`, `abduct`, `twist`, 단위 도)으로 적고, 내부에서는 쿼터니언으로 바꾼다 (`core/quat.py`).
- 계산 방법 (어느 관절에 무엇을 쓸지는 자세 입력이 정한다):
  1. `curves`: 3D 곡선 위에 관절 묶음을 배치. 첫 관절은 곡선 시작에 두고, 다음 관절은 앞 관절에서 직선 거리가 뼈 길이인 곡선 위 첫 점에 둔다 (SP-4, 뼈 길이 유지). 곡선이 짧으면 남은 관절은 끝 접선으로 곧게 잇고, 곡선이 길면 끝이 남는다. 둘 다 경고한다.
  2. `ik`: 목표점을 향한 두 마디 해석적 IK. 굽힘 방향 힌트를 받는다.
  3. `rotations`: 관절 회전 값(순운동학).
  4. `overrides`: 마지막에 덮어쓰는 관절 값.
- 계산 규칙 (t16, `skeleton/solve.py`, `ik.py`):
  - 관절을 부모부터 한 번씩 훑는다. 관절마다 월드 회전을 정하고, 위치는 부모 위치 + 부모 회전 × 기준 자세 오프셋이다. 그래서 뼈 길이는 늘 그대로이고, 부모가 돌면 그 아래가 같이 돈다.
  - 곡선은 모양(뼈 방향)을 정한다. 곡선의 이웃 두 관절 가운데 부모 쪽이 자식 쪽 뼈를 배치 방향으로 맞추는 가장 작은 회전으로 돈다. 위치까지 곡선 그대로인 것은 뿌리 관절이 곡선에 있을 때뿐이다. 아니면 곡선의 맨 위 관절이 부모에서 이어진 자리에 오고, 나머지가 그 모양을 따른다. 이때 떨어진 거리를 경고한다.
  - 곡선이 맨 위 관절에서 두 자식으로 갈라지면 앞쪽 자식 뼈를 정확히 맞추고, 뒤쪽은 앞쪽 뼈를 축으로 도는 회전으로 가장 가깝게 맞춘다. 벗어난 거리를 경고한다.
  - `ik`: 사슬 뿌리 위치가 정해지는 차례에 두 마디 해석적 IK로 가운데·끝 자리를 구하고, 뿌리와 가운데 관절이 그쪽을 향하게 돈다. `pole`은 뿌리 → 목표 축에 수직인 성분만 쓴다. 닿지 않으면 사슬 길이의 0.9995배까지 목표 쪽으로 펴고, 너무 가까우면 |l1 − l2|의 1.0005배까지 접고 경고한다. pole이 축과 나란하면 지금 자세의 위 뼈 방향으로 굽힘 방향을 정하고 경고한다.
  - 사슬 뿌리는 곡선에 놓여도 되지만 곡선에서 자식 쪽 이웃을 가지면 안 된다 (방향을 곡선과 IK가 함께 정하게 되므로 입력 오류).
  - `rotations`: 곡선·IK가 방향을 정한 관절에는 `twist`만 쓴다 (정해진 뼈를 축으로 돈다). `flex`·`abduct`는 쓰지 않고 경고한다. 나머지 관절은 부모 대비 로컬 회전 R = R_flex · R_abduct · R_twist (관절 로컬 축 기준)다.
  - `overrides`: 앞에서 정한 그 관절의 로컬 각도를 구해 준 축만 바꾸고 다시 만든다. abduct ±90°에서는 flex와 twist를 나눌 수 없어 twist를 0으로 두고 같은 회전을 만든다. 곡선·IK 결과를 깨도 막지 않고, IK 끝이 목표에서 1e-6 넘게 떨어지면 경고한다.
- 결과 (`drawsmith skeleton <골격> <자세> [--view] [--scale PX] [--origin X Y] --json`):
  - `camera`: 시점 이름, yaw, pitch, 목표점, scale, origin. `--view`는 자세 파일 `camera.view`만 바꾸고 pitch·target은 파일 값을 쓴다.
  - `joints`: 관절별 `position`(3D), `screen`(u 오른쪽, v 위), `depth`(클수록 멂), `pixel`(x 오른쪽, y 아래, 1/1024 px).
  - `bones`: 부모 → 자식별 `length`, `foreshortening`(투영 길이 / 실제 길이).
  - `ik`: 사슬별 목표점과 끝 관절까지 거리. `warnings`: 곡선·IK·회전 경고.
  - 픽셀 변환 기본값은 중립값(1H당 1 px, 목표점 픽셀 (0, 0), 카메라 목표점 원점)이다. 그림 크기와 배치는 호출자가 `--scale`, `--origin`, `camera.target`으로 정한다.
  - 3D·화면 좌표, 깊이, 길이, 단축 비율은 소수 6자리로 반올림한다. 오류는 `{ok: false, error, where}`, 종료 코드 1이다.
- 가동 범위는 도구가 막지 않는다. 범위 검사는 스킬 규칙 파일이 측정으로 한다.
- 골격 객체 `drawsmith.skeleton/1` (t15, `skeleton/schema.py`):
  - `joints`: 관절 목록. 부모가 자식보다 앞에 온다. 처음 관절이 뿌리이고 `position`(기준 자세 3D 위치)을 갖는다. 나머지는 `parent`, `length`(양수), `direction`(기준 자세에서 부모 → 관절 방향)을 갖는다. 기준 자세는 모든 회전이 0인 자세다.
  - 관절 로컬 축: 관절 회전은 그 관절 아래 전체를 돌린다. `bone`(로컬 +y, 움직이는 뼈의 기준 방향)과 `flex_axis`(로컬 +x, 굽힘 축)는 쓰지 않아도 된다. `bone` 기본값은 자식이 하나면 그 자식 방향, 자식이 없으면 자기 방향, 그 밖에는 +y다. `flex_axis` 기본값은 +x에서 `bone` 성분을 뺀 방향이다. 양수 굽힘 방향은 `flex_axis` 방향(오른손 법칙)으로 체형 파일이 정한다.
  - `chains`: 두 마디 IK 사슬 이름 → [뿌리, 가운데, 끝]. 앞 관절이 다음 관절의 부모다.
  - `skeleton` 명령의 골격 파일은 체형 파일(`skeleton` 키)이나 골격 객체 그대로 받는다 (`io/files.py`).
- 자세 입력 검사: 관절 이름은 골격에 있어야 한다. 곡선의 이웃 관절은 부모·자식 사이이고, 한 관절은 곡선 하나에만 놓인다. `ik`는 골격 `chains` 이름을 쓰고, 사슬의 가운데·끝 관절은 곡선에 놓이거나 다른 사슬과 겹칠 수 없다. 회전 값은 `flex`/`abduct`/`twist` 중 하나 이상이다. `reference`를 쓰면 `source`와 `license`가 있어야 한다. 시점 이름은 카메라가 검사한다.
- 오류는 JSON 경로로 위치를 짚는다. 이름 키는 `rotations["arm.left.shoulder"].flex`처럼 쓴다.

자세 입력 예시 (값은 스킬 폴더에 있음):
```json
{
  "format": "drawsmith.pose/1",
  "curves": [{ "id": "gesture", "points": [[0, 7.2, 0.3], [0, 4.5, 0], [0.2, 2.0, -0.8], [0.3, 0, -2.4]],
               "joints": ["head", "neck", "chest", "waist", "pelvis", "hip.left", "knee.left", "ankle.left"] }],
  "ik": { "arm.right": { "target": [0.4, 4.0, 2.2], "pole": [0, 0, -1] } },
  "rotations": { "arm.left.shoulder": { "flex": 20, "abduct": 10 } },
  "overrides": { "arm.left.elbow": { "flex": 40 } },
  "camera": { "view": "three_quarter_left", "pitch": -5 },
  "reference": { "source": "CMU mocap", "subject": "...", "trial": "...", "frame": 0, "license": "..." }
}
```

### D-04 그림 파일과 레이어 (2026-12-14 변경, 단계 캐시 대체)
- 단계(동세·구조·윤곽·선) 파이프라인과 단계 캐시는 없앤다. 단계는 스킬의 그리는 순서이고, 도구에는 레이어로만 남는다.
- 그림 파일 하나가 그림 전체다. 렌더는 `픽셀 = 렌더(그림 파일)`인 순수 함수다.
```json
{
  "format": "drawsmith.drawing/1",
  "canvas": { "width": 1500, "height": 2000, "paper": { "texture": true, "seed": "paper" } },
  "view": "side_left",
  "layers": [ { "id": "gesture", "visible": false }, { "id": "structure", "visible": false },
              { "id": "contour", "visible": true }, { "id": "line", "visible": true } ],
  "landmarks": { "heel.left": [612.5, 1890.0] },
  "strokes": [ { "id": "line/arm.left.upper/outer/0", "layer": "line", "order": 0,
                 "points": [[...]], "width": [...], "alpha": [...],
                 "brush": { "taper": [0.1, 0.2], "jitter": 0.3, "passes": 2, "wobble": 1.0 },
                 "source": { "note": "...", "rule": "R-018" } } ],
  "erasers": [ { "id": "erase/arm.left.upper/cut/0", "layers": ["line"], "order": 1, "points": [[...]],
                 "width": 6, "strength": 1.0, "mark": false, "source": { "note": "T자 교차" } } ],
  "labels": [ { "text": "걷기 · 측면", "at": [40, 60] } ]
}
```
- 그리는 순서는 `order` 오름차순이다. `order`는 도구가 넣을 때 매기는 0 이상 정수이고 `strokes`와 `erasers`를 통틀어 하나다. 두 목록이 따로 있어 파일 순서만으로는 둘 사이 순서가 정해지지 않기 때문이다 (t36에서 변경). 지우개 획은 자기보다 `order`가 작은 같은 레이어 선에만 작용한다.
- 선·지우개 획 ID는 그림 파일 안에서 하나여야 한다. 겹치면 명령이 오류를 낸다. ID 형식은 권장만 한다 (D-11).
- 선의 `width`, `alpha`는 숫자 하나 또는 점마다 값을 적은 목록이다. `alpha`를 빼면 1.0이다. `source`는 부르는 쪽이 넣는 자유 객체다. `brush` 키는 D-05에 정한다. 그림 파일 층(drawing)은 render에 의존하지 않으므로 `brush`가 객체인지만 보고, 키 검사는 렌더할 때 `render/brush.py`가 한다.
- `view`는 선택 키로, 그린 시점 이름이다 (t24 추가). 그림 파일 층은 이름 형식(영문 소문자, 숫자, `_`)만 보고, 실제 시점 이름(`geometry/camera.py` VIEWS)인지는 `check`가 본다. `new --view`로 넣는다.
- 모르는 키는 오류다. 저장은 키 순서를 고정해 같은 내용이면 같은 바이트이고, 임시 파일에 쓴 뒤 바꿔치기한다.
- 숨긴 레이어는 렌더에서 빠지지만 측정과 검사에는 쓸 수 있다.
- 렌더 (`render/compose.py`, t23): 보일 레이어는 기본이 `visible`이고 `--layers`를 주면 그것만 보인다(순서는 그림 파일 순서). 레이어마다 선을 `order` 오름차순으로 긋고, 레이어끼리는 `layers` 순서대로 투과율을 곱한다. 브러시 키는 렌더 전에 숨긴 레이어까지 모두 검사하고, 틀리면 PNG를 쓰지 않고 키 경로(`strokes[i].brush.키`)와 함께 종료 코드 1로 끝난다. 지우개 획은 레이어 안에서 선과 함께 `order` 순서로 처리한다 (D-15, t34).

### D-05 선 래스터라이저와 브러시는 직접 만든다
- numpy로 "폴리라인까지의 거리 → 덮임 비율" 방식의 안티에일리어싱 래스터라이저를 만든다 (`render/raster.py`, 완료). 꼭짓점마다 굵기와 진하기를 보간한다. 계산은 선의 바운딩 박스 안에서만 한다.
- 브러시는 래스터라이저 위에 얹는다 (`render/brush.py`, 완료). 선 하나를 패스 목록 `(points, widths, alphas)`로 풀고, 패스마다 래스터라이저로 긋는다. 키는 모두 선택이고 빼면 효과가 없다.
  - `taper`: [시작, 끝]. 선 길이에 대한 비율(각각 0~1, 합 1 이하). 그 구간에서 굵기가 0까지 가늘어진다.
  - `jitter`: 필압 떨림 세기(0~1). 굵기와 진하기를 흔든다.
  - `passes`: 여러 번 긋기(1~8). 패스마다 떨림과 흔들림이 다르다. 겹쳐 그은 진하기가 원래 `alpha`가 되도록 패스 진하기를 `1 − (1 − alpha)^(1/passes)`로 나눈다.
  - `wobble`: 선 흔들림 크기(px, 0~20). 선과 수직으로 느리게 비켜 간다.
- 필압 떨림 = 느린 강약 + 짧은 떨림 + 힘이 들어가는 곳. 느린 강약과 짧은 떨림은 간격이 제각각인 조절점(로그정규·균등 분포)을 코사인 보간하고, 힘이 들어가는 곳은 위치·폭·세기·개수를 뽑는다. 모든 간격은 px 단위라 꼭짓점 수와 무관하다. 브러시를 쓰면 마디를 2 px 이하로 나누되 원래 꼭짓점은 남긴다.
- 난수는 선 ID와 패스 번호의 시드(D-06)에서만 나온다. 같은 선 ID면 같은 값이다.
- 강세와 맺음의 위치, 앞뒤에 따른 굵기는 그리는 쪽(아트 담당 스킬)이 `width`, `alpha`로 정한다. 브러시는 인체, 자세, 규칙을 모른다.
- Pillow는 PNG 입출력과 라벨 글자에만 쓴다.

### D-06 결정성
- **같은 그림 파일이면 같은 픽셀**이다. 계산 명령(골격, 투영, 도형, 클리핑, 측정)도 같은 입력이면 같은 값이다.
- 난수는 선 ID에서 만든다. 시드는 `hash(stroke_id, pass_index)`, 고정 접두값 `drawsmith-seed`(blake2b `person`). 선 하나를 바꿔도 다른 선의 난수는 그대로다.
- 좌표는 래스터화 직전에 1/1024 픽셀 단위로 양자화한다. 계산 명령의 JSON 출력 숫자도 고정 자릿수로 반올림한다.
- **고정 렌더 환경**: 맥(macOS) arm64 또는 x86_64(인텔 맥, 2026-12-16 추가), Python 3.14.6, numpy 2.4.6, Pillow 12.2.0 (`requirements.lock`), 번들 폰트 `data/fonts/NotoSansKR-Regular.otf`(SIL OFL 1.1). 기준 이미지는 두 환경 중 어디서든 승인할 수 있다.
- 두 환경의 픽셀이 같은지는 CI(macOS arm64) 회귀 검사로 계속 대조한다. 인텔 맥에서 승인한 기준 이미지가 CI에서 어긋나면 기준 환경을 하나로 줄이는 결정을 다시 한다 (기록 20261216-2236). 그 밖의 환경에서 픽셀까지 같은지는 보장하지 않는다.

### D-07 국소성 (2026-12-14 변경)
- 렌더 레이어는 **잉크**(선 레이어 전체), **라벨**, **종이**로 나뉜다. 국소성과 이미지 회귀는 잉크로 판정한다.
  - 합성 (t23): 종이 위에 잉크(흑연색, 농도 × 0.98), 그 위에 라벨(번들 폰트 24 px, `at`은 글자 왼쪽 위)을 얹어 8비트 RGB PNG로 쓴다. 종이는 바탕색 (0.955, 0.93, 0.875)에 `texture`가 켜져 있으면 가우시안 결(σ 0.018)을 더한다. 결 난수는 `paper.seed`에서만 나오고 선 ID 시드와 접두값이 다르다 (`drawsmith-paper`). 값은 크로키 시제품 종이와 같다.
- 선(또는 지우개 획)을 넣거나 빼면, 편집 결과의 `bbox` 밖 잉크 픽셀은 바뀌지 않는다. 선마다 계산이 독립(D-05, D-06)이라 구조로 보장된다.
  - `bbox`는 바뀐 선마다 원래 꼭짓점 바운딩 박스에 닿는 범위를 더한 것의 합집합이다 (t26). 닿는 범위는 브러시 흔들림 최대 비켜남 + 최대 반지름(필압 떨림이 있으면 × `JITTER_WIDTH_GAIN_MAX`) + 안티에일리어싱 0.5 px + 여유 0.01 px다 (`core/reach.py`). 그림 파일 층과 렌더 층이 같은 계산을 쓴다.
  - t26 이전에는 최대 굵기의 절반만 더해서, 흔들림이 큰 선은 `bbox` 밖 픽셀이 바뀌었다.
- 이웃 부위까지 다시 그릴지(예: 허리 도형이 바뀌어 흉곽 선도 다시 긋기)는 스킬이 정한다. 도구는 실제로 바뀐 선 기준으로만 판정한다.
- 근거: SP-3 (부위별 계산은 영역 밖 차이 0).

### D-08 클리핑 (2026-12-14 변경)
- 도구는 폴리곤 클리핑을 준다: 폴리라인을 하나 이상의 폴리곤 안·밖으로 잘라 조각을 돌려준다 (`drawsmith clip`). 폴리곤 합집합도 준다.
- 클리핑 (`geometry/clip.py`, t32): 폴리곤 파일, `drawsmith shape --json` 출력, 도형 파일을 모두 받는다. 폴리곤을 여러 개 주면 합집합 기준으로 자른다. 선분을 폴리곤 변과의 교점에서 나누고 토막 중점을 짝홀 규칙으로 판정한다. 조각은 `stroke add`에 바로 넣을 수 있는 선이다: ID는 `<원래 ID>:<번호>`, 점마다 적은 `width`·`alpha`는 잘린 점에서 선형 보간, 나머지 키는 그대로. 조각마다 원래 선의 호 길이 구간(`range`)을 따로 준다. 끊긴 끝 처리는 이 값을 보고 스킬이 한다. 폴리곤 변 위를 그대로 따라가는 선은 안·밖이 정해지지 않는다.
- 합집합 (`clip.union`, t32): 폴리곤 방향을 맞춘 뒤 변을 서로의 교점에서 나누고, 다른 폴리곤 안에 들지 않는 토막을 이어 경계 고리(바깥과 구멍)를 만든다. 겹치는 변은 같은 방향이면 하나만 남기고 반대 방향(맞닿은 경계)이면 둘 다 뺀다. 라이브러리 함수로만 두고 CLI 옵션은 없다. 측정(t24)이 쓴다.
- 무엇이 앞이고 어떤 선을 끊을지(T자 교차, 끊기는 끝 가늘게)는 스킬이 깊이 값을 보고 정한다. 끊는 방법은 두 가지다: 클리핑한 조각만 선으로 넣기, 또는 지우개 획(`cut`)으로 지우기.

### D-09 지면과 무게: 스킬 몫 (2026-12-14 변경)
- 발 접점, 지지 상태 판정(`single`, `double`, `seated`, `airborne`), 분절 질량 비율표(Dempster 계열), 동작 방향 검사는 스킬 지식이다.
- 도구는 측정 연산으로 돕는다: 기준점 가중 중심, 볼록 껍질, 점이 다각형 안에 있는지, 높이 차.

### D-10 측정과 규칙 파일 평가 (2026-12-14 변경)
- 규칙 내용은 도구에 없다. 도구는 측정 연산과 규칙 파일 평가기만 갖는다.
- 측정 연산은 선언형 식이다 (임의 코드 실행 없음): `point`(기준점, 관절, 선 끝점), `distance`, `dx`/`dy`, `offset`(점과 직선 사이 부호 있는 거리), `angle`, `ratio`, `centroid`(가중치), `hull`, `contains`, `overlap`, `bbox`, `count`.
- 규칙 파일 하나에 규칙 하나다.
```json
{
  "format": "drawsmith.rule/1",
  "id": "R-002", "category": "비례", "source": "시트 03 지적",
  "applies": { "views": ["any"] }, "cross_check": ["R-003", "R-004"],
  "measure": { "op": "ratio",
               "a": { "op": "distance", "from": "lm:shoulder.left", "to": "lm:elbow.left" },
               "b": { "op": "distance", "from": "lm:head.top", "to": "lm:chin" } },
  "expect": { "min": 1.4, "max": 1.6 },
  "targets": ["drawings/walk__male_7_5__side.drawing.json"]
}
```
- `drawsmith check <그림 파일> <규칙 파일·폴더>`는 규칙마다 측정값, 기대 범위, 통과 여부, 근거 기준점·선 ID를 리포트(JSON, 시트 라벨)로 낸다. `applies`가 그림 파일의 시점 정보와 맞지 않으면 "해당 없음"으로 적는다.
- 측정식 문법 (t24 확정, 전체는 `check/expr.py` docstring):
  - 점 참조: `lm:<이름>`, `stroke:<ID>:start|end`, `[x, y]`, 점을 내는 식. 점 묶음: `stroke:<ID>`, `strokes:<접두어>`, `layer:<ID>`, `landmarks:<접두어>`, 점 참조 목록, `hull` 식. 다각형: `hull` 식, `stroke:<ID>`, 점 3개 이상 목록.
  - 각도: `angle`의 `from`·`to`는 방향각(0 = 화면 오른쪽, 90 = 화면 위, (−180, 180]), `a`·`at`·`b`는 at에서 잰 사이각(0~180).
  - 값은 그림 파일 데이터에서만 읽고 숨긴 레이어 선도 읽는다. 숫자와 좌표는 소수 6자리로 반올림하고 판정도 반올림한 값으로 한다.
  - `measure`의 측정식 인자: `{`로 시작하면 JSON, `-`면 표준 입력, 나머지는 파일 경로.
- 규칙 파일: 필수 키는 `format`, `id`, `measure`, `expect`. `expect`는 숫자면 `min`·`max` 중 하나 이상(경계 포함), 참/거짓이면 `is`. `applies`를 빼면 모든 시점. 폴더는 하위 폴더까지 `*.json`을 상대 경로 순으로 읽고 ID가 겹치면 오류다. 함께 읽지 않은 `cross_check` ID는 경고만 낸다.
- 판정: `pass` 통과, `fail` 위반, `n/a` 해당 없음, `error` 측정 실패(없는 기준점, 0으로 나눔, 시점 정보 없음, 모르는 시점). 시점은 `check --view`, 없으면 그림 파일 `view`다.
- 종료 코드: 모두 통과·해당 없음이면 0, 위반이나 측정 실패가 하나라도 있으면 4, 그림 파일·측정식·규칙 파일 형식 오류면 1 (오류 위치는 `<규칙 파일>:<JSON 경로>`).
- 그리는 방식에 관한 규칙(예: 가까운 팔다리가 몸통 선을 가림)도 측정으로 검사할 수 있게 쓴다. 측정으로 못 쓰는 규칙은 스킬이 도구 개선 요청(새 측정 연산)을 남긴다.

### D-11 선 출처 (2026-12-14 변경)
- 출처 내용은 부르는 쪽이 넣는다. 선·지우개 획마다 `source`(자유 JSON: 근거, 규칙 ID, 자세 값 키 등)를 받는다.
- 도구가 더하는 것: 레이어, 그림 파일 안 순서, 그 선을 덮은 지우개 획 ID.
- 조회: `drawsmith trace <그림 파일> <선 ID>`, `drawsmith trace <그림 파일> --at x y` (그 픽셀에 잉크를 남긴 선 찾기).
- 덮은 지우개 획: 같은 레이어를 대상으로 하고 `order`가 더 크며, 선 덮임과 지우개 덮임이 둘 다 0보다 큰 픽셀이 하나 이상인 지우개 획이다 (바운딩 박스 어림 아님). 지우개 획 ID로 조회하면 거꾸로 그 획이 덮은 선이 나온다.
- `--at`: 렌더와 같은 순서로 그 픽셀을 다시 계산해 선마다 남긴 잉크(`ink`)를 나눈다. 합은 렌더 잉크 값과 같다. 보일 레이어는 렌더 기본(`visible`)을 따르고, 그 픽셀을 지운 지우개 획 ID(`erased_by`)도 붙인다.
- 빠르게 거르기: 선마다 닿는 범위 박스(원래 꼭짓점 바운딩 박스 ± `brush.reach`)를 먼저 구해, 픽셀 중심이 박스 밖인 선은 래스터화하지 않는다. `reach`는 흔들림 최대 비켜남(선 ID 난수의 조절점 값) + 최대 반지름(필압 떨림이 있으면 × `JITTER_WIDTH_GAIN_MAX`) + 0.5 px + 여유다. 박스 밖 덮임은 0이므로 결과는 거르지 않을 때와 같다. 덮은 지우개 획 판정도 박스가 안 만나는 짝은 건너뛴다. 선 5000개(1500×2000)에서 `--at` 3.44초 → 0.12초.
- 선 ID 형식은 권장만 한다: `{레이어}/{부위}/{종류}/{순번}`. 부위 단위 지우기(D-15)는 ID 접두어를 쓰므로 스킬이 이 형식을 지키는 것이 좋다.

### D-12 기준 이미지 (2026-12-15 변경)
- 기준 이미지는 잉크 레이어만 회색조+알파 PNG로 저장한다. 메타데이터 `.json`(도구 버전, 그림 파일 해시, 승인 날짜)을 함께 둔다.
- 도구는 그림 파일 하나를 기준 이미지 하나와 비교하는 일만 맡는다. 폴더 구조, 이름 규칙, 무엇을 검사할지, 변경이 좋은지는 부르는 쪽이 정한다.
- `drawsmith regress <그림 폴더> [--baselines <기준 폴더>]`: 그림 폴더 바로 아래의 `<이름>.drawing.json`을 렌더(보이는 레이어)해 기준 폴더의 `<이름>.png`와 비교한다. `--baselines`를 빼면 그림 폴더에서 찾는다. 그림 파일과 기준 이미지를 한 폴더에 두든 따로 두든 된다.
- 그림 폴더를 주지 않으면 도구 저장소의 고정 선 묶음을 `tests/baselines/`와 비교한다 (래스터라이저 회귀).
- 기준 이미지가 없는 그림 파일은 "기준 없음"(실패), 그림 파일 짝이 없는 기준 이미지는 알리기만 한다 (결과에 반영하지 않음).
- 입력 해시는 정규화한 그림 파일 내용(`document.dumps`)으로 구한다. 줄바꿈·키 순서만 다른 파일은 같은 입력이다.
- 갱신: `--update`로 후보 이미지와 차이 이미지를 만들고, 검토자가 승인하면 `--approve`로 바꾼다. 후보는 도구 저장소의 `out/regress/<기준 폴더 이름>/`(그림 폴더를 주지 않으면 `out/regress/`)에 두고, `--candidates`로 바꿀 수 있다. 부르는 쪽 폴더는 승인할 때만 바뀐다. 후보 폴더와 기준 폴더가 같으면 인자 오류다.
- 지키는 제약: 픽셀 차이 0이어야 통과, 고정 렌더 환경이 아니면 승인하지 않음.
- Git LFS는 쓰지 않는다.

### D-13 테스트 도구
- 표준 라이브러리 `unittest`를 쓴다. pytest를 원하면 개발 전용 도구로 따로 승인받는다.

### D-14 레퍼런스 입력 (2026-12-14 변경)
- BVH 파서를 직접 만든다 (텍스트 형식, numpy만으로 충분).
- `drawsmith import-bvh <파일> --frame N --map <관절 대응 파일>`: BVH 관절 이름을 골격 관절 이름으로 바꾸는 대응은 입력으로 받는다. 결과는 자세 입력 형식(`rotations` + `reference`)이다.
- 어떤 프레임을 고르고 동세 곡선을 어떻게 맞출지는 스킬이 정한다. 원본 BVH는 어느 저장소에도 넣지 않는다 (재배포 금지 조건).

### D-15 지우개
- **선 단위 지우기**: 선 ID나 ID 접두어로 그림 파일에서 선을 뺀다 (`drawsmith erase <그림 파일> --stroke <ID> | --prefix <접두어>`). 부위 수정은 스킬이 그 부위 선을 빼고 다시 긋는 방식이다. 다른 선은 그대로라 픽셀도 그대로다 (D-07).
- **지우개 획**: 폴리라인, 굵기, 세기(0~1, 빼면 1), 대상 레이어를 갖는다. 래스터라이저(D-05)로 덮임을 계산하고(진하기 1), 대상 레이어 잉크에 `잉크 × (1 − 덮임 × 세기)`로 적용한다 (`drawsmith erase <그림 파일> --path <획 파일>`, `render/eraser.py`).
  - 레이어마다 선과 지우개 획을 `order` 오름차순으로 처리한다. 그래서 지우개 획은 먼저 그은 선만 지우고, 지운 뒤 그은 선은 그대로다.
  - 덮임이 0인 픽셀은 값이 정확히 그대로다. 지우개 획을 넣거나 빼도 그 획의 바운딩 박스 밖은 바뀌지 않는다 (D-07).
  - 선 단위 지우기(`--stroke`, `--prefix`)는 선과 지우개 획을 함께 본다. ID 공간이 하나라서 지우개 획도 같은 방법으로 뺀다. `--stroke`는 ID 여러 개를 받는다. 맞는 것이 없으면 오류이고 그림 파일은 그대로다 (t34).
  - ID 예: `erase/{부위}/{종류}/{순번}`, 종류 예 `trim`(넘친 끝), `cut`(겹침 끊기), `lift`(탐색 선 걷기).
- **지운 자국**: 옵션. 지우개 획의 `mark: true`로 켜고 기본은 끔. 켜면 지운 자리의 종이를 흰색 쪽으로 `0.3 × 덮임 × 세기`만큼 밝힌다(`MARK_LIFT`, 임시 값). 종이에만 얹고 잉크 값은 바꾸지 않으므로 국소성·이미지 회귀 판정에는 영향이 없다. 대상 레이어가 하나도 안 보이면 자국도 안 남는다 (t34).
- 결정성: 지우개 획에 난수가 필요하면 획 ID에서 만든다 (D-06).

### D-16 명령 묶음 (2026-12-14 추가)
- `drawsmith apply <그림 파일> <명령 파일>`: 선 넣기·빼기, 지우개 획, 기준점, 레이어 설정을 담은 명령 목록을 순서대로 적용한다. 하나라도 실패하면 그림 파일을 바꾸지 않는다.
- 명령 파일 형식 `drawsmith.commands/1`: `{"format": "drawsmith.commands/1", "commands": [{"op": ...}, ...]}`. `op`는 `stroke.add`(`strokes`), `stroke.remove`(`ids`), `landmark.set`(`name`, `at`), `layer.add`(`id`, `visible`), `layer.set`(`id`, `visible`), `erase.ids`(`ids`), `erase.prefix`(`prefix`), `erase.add`(`erasers`) (지우개는 t34).
- 명령마다 `--json`으로 결과(바뀐 ID, 바운딩 박스, 오류 위치)를 낸다. 오류 위치는 JSON 경로다 (예: `commands[2].ids[0]`). 그림 파일·명령 오류는 종료 코드 1이다.

### D-17 인물 계산 명령 (2026-12-15 추가)
아트 담당이 그림마다 계산 스크립트를 새로 쓰지 않게, 반복되는 계산을 명령과 데이터 파일로 옮긴다. 무엇을 어디에 세우고 어떤 시도를 고를지는 파일을 쓰는 쪽이 정하고, 명령은 계산과 측정만 한다.
- `skeleton --fit W H [--pad] -o <파일>`: 인물을 종이 가운데 두는 origin을 계산하고 결과를 파일로 쓴다. 인물이 종이보다 크면 종이를 늘린다 (`camera.size`).
- `mass <체형 파일> <자세 파일> <덩어리 파일>`: 덩어리 파일 `drawsmith.masses/1`(틀, 변수, 관 덩어리의 축·앞 방향·단면표·볼록, 타원체, 그룹)을 계산해 화면 바깥선을 `drawsmith.polygons/1`로 쓴다. 식은 선언형 JSON(관절 이름, 틀 축, 변수, `add`·`sub`·`mul`·`mid`·`unit`·`neg`·`reject`·`cross`, 체형 파일 값 `landmark`·`rest`·`section`, 관절 월드 회전으로 기준 자세 방향을 돌리는 `turn`, `{side}`에 따라 고르는 `side`)이고 코드를 실행하지 않는다. `--side both`는 두 쪽을 계산해 덩어리·그룹에 `.left`·`.right`를 붙이고, 그룹은 두 쪽을 합친 바깥선도 원래 이름으로 낸다 (정면 그림의 몸통과 두 팔 한 윤곽). `turn: [관절, 식]`은 덩어리 앞 방향용이다. 관절 위치만으로는 편 관절이나 앞·위로 든 팔다리에서 앞 방향이 0 벡터가 되거나 굽힘과 벌림을 구분하지 못한다 (t51). 바깥선은 덩어리 단면 고리를 투영한 볼록 껍질들을 마스크로 합쳐 등고선을 딴다. `--corners DEG`는 바깥선마다 꺾임이 DEG 이상인 자리를 내고, 자리마다 가장 가까운 이름 붙은 점(관절과 덩어리 파일 선택 `marks: {이름: 식}`)을 `near: {name, px}`로 붙인다. 이름과 위치는 파일 쪽이 정한다. 선택 `balance`(분절 위치·질량, 지지점)로 무게중심 픽셀과 지지 범위 안인지 낸다. 관절 이름과 질량 값은 모두 파일에서 온다 (AC-10).
- `curve <선 계획 파일>`: 선 계획 `drawsmith.curves/1`에서 선을 만든다. 모양은 `chain`(찍은 점 잇기), `bridge`(닫힌 선 모서리를 잇는 선, 부풀림 비율), `line`(닫힌 선 또는 두 점 사이 조각), `splice`(닫힌 선 구간을 고른 선으로 바꿈). 뒤처리 `fair`·`smooth`, 굵기·진하기는 값 또는 빛 방향(`light`, 바깥쪽은 닫힌 선의 감김으로 정하고 `cut` 조각은 부모 닫힌 선을 따른다. chain·bridge는 닿는 닫힌 선(`join` 또는 `on`) 안팎을 법선 양쪽 6px 점으로 재서 정하고, 정할 수 없을 때만 선 자체 감김을 쓴다, t50), 가림은 `clip`. 항목마다 굽음 측정(꺾임, 몰림, 선반, 오목, 굽음 뒤집힘, 이음 꺾임, 편 거리)을 리포트로 낸다. `-o`는 선 파일, `--add`는 그림 파일에 넣기(같은 ID는 바꿈), `--polygons`는 닫힌 결과를 폴리곤 파일로. `--corners DEG`는 항목마다 꺾임이 DEG 이상인 자리(`corners: [{x, y, deg}]`, 호 길이 `--merge` px 안은 하나로 묶고 가장 큰 꺾임을 남김)를 리포트에 넣는다. 기준값은 부르는 쪽이 정하고, 도구는 자리만 알린다. bridge 항목에 `"try": {"near": [...], "half": [...], "bulge": [...], "sigma": [...]}`를 적고 `--tries`를 주면 조합마다 탐색 선 `explore/<id>/<값>`(예: `explore/l_heel/n978,1218_h55_b0.25`)을 그 항목 바로 앞에 만들어 같이 측정한다. 원래 항목은 그대로이고, 플래그가 없으면 `try`는 무시한다. 탐색 선의 `source.try`에 조합 값이 있다. 어느 후보를 고를지는 부르는 쪽이 정한다. line 항목에는 `"try": {"from": [...], "to": [...], "fair": [...]}`(from·to는 `cut`의 앞·뒤 점)를 쓴다. 열린 선 항목에 `"ends": [앞, 뒤]`(끝마다 `join`·`T`·`overlap`·`open` 또는 `{"type", "on": 선}`)를 적으면 join이 아닌 끝은 `end_px`(필수, 기본값 없음) 호 길이 안의 꺾임을 `corner_deg`·`crowd_deg`에서 빼고 `end_corner_deg`로 따로 낸다. join 끝만 `join_deg`를 재고, `on`이 있는 끝은 그 선까지 거리 `end_gap_px`와 닫힌 선 안쪽인지 `end_inside`를 잰다. 재지 않은 끝은 null. `--corners`의 열린 선 자리에는 가까운 끝까지 호 길이 `from_end`가 붙는다. 선 계획에 `bans: {corner_deg, crowd_deg, shelf_px, join_deg, end_gap_px}` 한계를 적으면 `--tries`일 때 금지를 통과한 탐색 선이 하나도 없는 항목을 `warnings`로 알린다. 한계값의 기본값은 도구에 없다.
- `sheet --try <선 파일>`: 그림 위에 시도 선마다 한 칸씩 빨갛게 겹친 시트. `--around`는 칸마다 그 선 둘레만 자른다. `--marks DEG`는 그림 칸에 100px 격자와 꺾인 자리(빨간 원, 좌표, 각도)를 그린다.
- `slice <폴리곤 파일> [--id ID...] (--y Y... | --x X... | --every PX | --line X1 Y1 X2 Y2)`: 자르는 선이 폴리곤과 만나는 점, 안쪽 구간, 폭(안쪽 길이 합), 양끝 길이를 폴리곤마다 낸다 (t46). 덩어리 폭을 jq로 읽지 않게 한다. 기준값은 없고 측정만 한다.
- 명령 묶음 `curves.add`(`spec`: 선 계획 파일 경로 또는 객체), 측정식 `bend`·`reversals`·`join`을 더한다.

### 예정 결정 (스펙 v3.0.0, 2026-12-16 추가)
스펙 v3.0.0(채색 일러스트, 기록 20261216-2047)에서 생긴 자리다. 선택지와 결정은 각 작업을 시작할 때 채우고 승인을 받는다. 아래 내용은 범위와 경계만 적은 것이고 확정된 설계가 아니다. 도구·스킬 경계(위 표)는 그대로 따른다: 도구는 기능과 형식, 값은 스킬.

#### D-18 채움과 색 (예정)
- 범위: 그림 파일에 닫힌 폴리곤 채움 항목, 선·채움의 색(RGB)과 진하기, 레이어 합성 방식(보통, 곱하기, 스크린 정도). 흑연 잉크 한 색은 기본값으로 남긴다.
- 정할 것: 그림 파일 형식 버전(`drawsmith.drawing/1` 확장 또는 `/2`), 채움과 선의 `order` 순서, 렌더의 투과율 합성(D-04, D-07)과 색 합성의 관계, 국소성(채움의 닿는 범위), 출처(D-11), 채움 가장자리 부드럽게·그라데이션·질감을 어디까지 넣을지.
- 스펙: Must 채우기, Must 색, Should 채움 결과 가장자리, Nice 배경 레이어. 단계 I3.

#### D-19 명암 도형 (예정)
- 범위: 빛 방향과 덩어리 단면(3D 관절, 단면 고리, D-17 `mass`)으로 그림자 영역 폴리곤을 계산하는 명령. 결과는 `drawsmith.polygons/1`. 무슨 색으로 칠할지는 스킬.
- 정할 것: 빛 입력 형식, 단면 고리마다 그림자 경계를 구하는 방식, 덩어리끼리 드리우는 그림자를 다룰지, 그림자 단계 수(S2 셀 그림자)를 도구가 받을지.
- 스펙: Must 명암 도형. 단계 I3.

#### D-22 부위 템플릿 배치 (2026-12-17 확정, t53)
| 선택지 | 장점 | 단점 |
|---|---|---|
| A. 2D 도안을 화면에서 관절 두 점에 맞춰 늘이고 돌림 | 단순 | 고개 돌림·젖힘, 3/4 시점, 단축을 표현 못함. 측면 머리 4개가 같은 모양이 됨 (템플릿 반복) |
| **B. 도안을 부위 3D 틀(관절 위치와 회전으로 만든 원점·축) 위에 두고 카메라로 투영 (채택)** | 시점·단축·기울기가 자동, 덩어리 계산(`mass` 식)을 그대로 씀, 겉면 법선으로 안 보이는 쪽을 뺄 수 있음 | 도안 점이 3D라 스킬 쪽 작성이 조금 더 듦 |
| C. 부위마다 3D 모델 | 가장 정확 | 범위 밖 (3D 모델링은 다른 도구) |

- 형식 `drawsmith.template/1` (스킬 파일): `frames`·`let`(덩어리 파일과 같은 식, `turn`·`side` 포함), `parts: [{"id", "frame": {"origin": 식, "x": 식, "up": 식} 또는 틀 이름, "scale": 수 또는 [sx, sy, sz], "surface": {"radii": [rx, ry, rz]}(선택), "strokes": [...]}]`.
  - 선 `{"id", "points": [점...], "closed", "width", "alpha", "cull", "brush"}`. 점은 틀 좌표 `[x, y, z]`(x 틀 x, y 위, z 앞, scale 곱함), 법선 있는 점 `{"p": [x, y, z], "n": [x, y, z]}`(타원체가 아닌 겉면, 신발 밑창 둘레 같은 것) 또는 겉면 위 `{"lon": 도, "lat": 도, "lift": 수}`(타원체 겉면, lon 0이 앞, + 쪽이 틀 x, lift는 겉면에서 바깥으로 띄울 거리). 점 사이는 겉면 점이면 경위도로 촘촘히 보간해 곡면을 따른다.
  - `cull: true`면 겉면 법선(겉면 점), `n`(법선 있는 점) 또는 틀 앞(`[x,y,z]` 점)이 카메라를 등진 점을 빼고 남은 구간마다 선을 나눈다. 고개를 돌리면 먼 쪽 눈·귀가 사라지는 것이 이것이다.
  - `width`·`alpha`는 값 또는 점마다 목록. 그 밖의 브러시·출처 키는 그대로 옮긴다.
- 명령 `place <체형> <자세> <템플릿> [--view --scale --origin|--fit --pad --style --side left|right|both] (-o 선파일 | --add 그림)`. `skeleton`·`mass`와 같은 투영. `--side both`면 `{side}` 부위를 두 번 놓고 ID에 `.left`·`.right`를 붙인다. 선 ID는 `<부위 id>/<선 id>`, 잘리면 `/<번호>`.
- 무엇을 그릴지(이목구비 비례, 손 모양, 표정)는 모두 스킬 템플릿 파일이 정한다. 도구는 틀 계산, 투영, 가리기만 한다. 다른 덩어리에 가려지는 것(머리 뒤로 간 손)은 `clip`으로 스킬이 정한다.
- 모듈 `drawsmith/figure/template.py`. 단계 I2 (이슈 #68).

#### D-20 화풍 입력: 체형 변형 (2026-12-16 확정, t49)
| 선택지 | 장점 | 단점 |
|---|---|---|
| A. `mass --section-mul`·`--set`을 그림마다 여러 번 | 이미 있음 | 길고, 골격 뼈 길이는 못 바꿈, 화풍 하나를 파일로 남길 수 없음 |
| **B. 화풍 파일 `drawsmith.style/1`의 `body`를 체형 파일 사본에 적용 (채택)** | 화풍 하나가 파일 하나, `skeleton`·`mass`가 같은 변형을 씀, 체형 파일은 그대로 | 체형 파일 구조(키 이름)를 화풍 파일이 알아야 함 |
| C. 등신·머리 비율 같은 이름 있는 값을 도구가 해석 | 파일이 짧음 | 어느 관절이 머리·다리인지 도구가 알아야 함 (경계 위반) |

- 형식: `{"format": "drawsmith.style/1", "body": {"lengths", "sections", "values"}, ...}`. 도구는 `body`만 읽고 선·채색·팔레트 같은 다른 키는 보지 않는다 (스킬 몫).
  - `lengths`: `{관절 이름 또는 glob: 배율}` → 골격 관절 `length`(부모에서 그 관절까지)에 곱함. 뿌리는 length가 없어 고르지 않음.
  - `sections`: `{단면 키 또는 glob: 배율 또는 [front, back, out, in]}` → 단면표는 t를 빼고 면마다 곱함. 숫자 목록·숫자 값은 배율 하나만.
  - `values`: `[{"path": [...], "mul" 또는 "set"}]` → 체형 파일 안 아무 값. 경로의 `{"name": X}`는 목록에서 name이 X인 항목 (관절 이름에 점이 있어 점 경로를 쓰지 않음). 뿌리 높이, landmarks처럼 위 둘로 못 고르는 값.
- 적용 순서 lengths → sections → values. 고른 것이 없는 이름·경로는 오류(오타 잡기). 원본 체형 파일은 바꾸지 않는다.
- 명령: `skeleton`·`mass`에 `--style <화풍 파일>`. `--json`에 적용 수 `style: {lengths, sections, values}`. 오류는 화풍 파일 안 경로(`body.lengths.<패턴>` 등)와 종료 코드 1.
- 등신·부위 비율을 배율로 바꾸는 계산, 다리가 길어질 때 뿌리 높이를 얼마나 올릴지는 스킬이 정해 파일에 적는다. 모듈 `drawsmith/io/style.py`. 단계 I1 (이슈 #58).

#### D-21 관절 이음 덩어리 (2026-12-16 확정, t48)
| 선택지 | 장점 | 단점 |
|---|---|---|
| A. 관 덩어리의 끝 옵션 (관마다 끝을 둥글게) | 파일이 짧음 | 이음 모양이 두 관 중 한쪽 값에 묶이고, 두 관의 굽힘 각을 알 수 없음 |
| **B. 별도 덩어리 종류 `joint` (채택)** | 두 관의 끝 고리와 굽힘 각을 함께 씀, 이름이 있어 그룹·`--corners`·출처에서 따로 부를 수 있음 | 파일에 항목 하나가 늘어남 |
| C. 2D 바깥선에서 오목한 자리 메우기 | 덩어리 계산과 무관 | 3D 단면·시점을 모르고, 메운 모양이 근거 없음 |

- 형식: `masses`에 `{"name", "joint": {"from": 관, "to": 관, "rings", "stretch", "fold", "bones"}}`. `from`·`to`는 joint보다 앞에 있는 관 덩어리 이름이다.
- 계산: `from` 관의 끝 고리에서 `to` 관의 첫 고리까지, 두 축 접선 사이 각(굽힘 각, 0 = 폄)만큼 두 접선이 이루는 면의 법선을 축으로 돌리며 고리 `rings`개(기본 9)를 잇는다. 고리 i는 앞 고리를 φ = 굽힘·i/rings만큼 돌린 것과 뒤 고리를 φ − 굽힘만큼 돌린 것을 i/rings 비율로 섞는다. 섞기 전에 두 고리의 점 번호를 맞춘다(번호 밀기·뒤집기 중 거리 합이 가장 작은 것). 편 쪽(굽힘 바깥)은 돌린 고리가 메우고, 굽힌 쪽은 두 관이 겹친다. 이웃 고리 쌍의 화면 볼록 껍질을 바깥선 합치기(D-17)에 넣는다. 양 끝에는 두 관의 이웃 고리를 붙여 편 관절을 옆에서 봐도 이음 자리가 남게 한다.
- 모양 값 (모두 파일 몫, 도구 기본값 없음): `stretch`는 편 쪽, `fold`는 굽힌 쪽 고리를 바깥으로 미는 양(체형 단위)이다. 고리 점마다 굽힌 쪽 방향과의 코사인 제곱 × sin(π·i/rings)를 곱해 가운데 고리에서 가장 크다. `bones`는 `[{"dir": 식, "dist": 값, "radius": 값}]`로, 관절 중심에서 dir의 두 축 평균 방향 수직 성분 쪽 dist 자리에 반지름 radius 공(뼈 돌기)을 둔다.
- 값은 숫자 또는 굽힘 각 표 `[[도, 값], ...]`(각도가 커지는 순서, 사이는 선형, 범위 밖은 끝값). 굽힘에 따라 모양을 바꾸는 식은 표 하나로 받는다.
- `mass --json`은 이음마다 `joints: {이름: {"bend_deg"}}`를 낸다. "두 덩어리" 금지 측정은 새 측정을 만들지 않고 `mass --corners`(꺾인 자리와 `near`)와 `slice`로 잰다. 기준값은 스킬.
- 국소성·결정성: 이음은 두 관의 고리만 쓰는 계산이라 같은 입력이면 같은 바깥선이다. 스펙: Must 관절 이음 덩어리, 단계 I1 (이슈 #57).

#### D-23 덩어리 매끈한 합침과 둥근 관 끝 (2026-12-17 확정, t55)
포효 그림 진단(기록 2026-12-17)에서 이음새 10곳 중 8곳이 꺾였다 (목–가슴 34~42°, 가슴–허리 42°, 골반–허벅지 59~74°, 발목 51~72°). 그룹 바깥선이 구성원 볼록 껍질의 합집합이라 이웃 덩어리 사이가 이어지지 않고, 관 끝 고리가 평평해 덩어리 밖으로 나온 끝이 선반이 된다. 관절 이음(D-21)은 굽힘이 있는 팔꿈치·무릎·어깨만 다룬다.

| 선택지 | 장점 | 단점 |
|---|---|---|
| A. 이음새마다 `joint` 덩어리 | 이미 있음 | 목·허리·고관절은 굽힘 축이 하나가 아니고, 고리를 돌려 잇는 계산이 맞지 않음. 덩어리 수가 배로 늚 |
| **B. 그룹의 `blend`: 지정한 덩어리 쌍 사이만 2D 거리장으로 매끈하게 합침 + 관 `caps` (채택)** | 쌍과 반지름을 파일이 정함, 겨드랑이·샅·머리와 팔 사이처럼 붙으면 안 되는 곳은 그대로, 계산이 바깥선 합치기 안에서 끝남 | 3D가 아니라 화면 거리라 시점마다 메움 모양이 조금 다름 |
| C. 3D 거리장(SDF)으로 몸 전체를 다시 계산 | 가장 정확 | 덩어리 계산 전체를 바꿔야 함, 느림 |

- 그룹 형식: `{"이름": [구성원...]}`(그대로) 또는 `{"이름": {"members": [...], "blend": {"r": 반지름, "pairs": [[a, b], ...]}}}`. `r`은 체형 단위(H)이고 도구가 `--scale`로 픽셀로 바꾼다. `a`·`b`는 덩어리 또는 그룹 이름이고 그 그룹의 구성원(하위 그룹 안 포함)이어야 한다.
- 계산: 그룹 마스크(구성원 껍질 합집합)를 만든 뒤 쌍마다 두 구성원 마스크에서 바깥 거리 dA·dB(반지름 r 안에서 정확한 유클리드 거리)를 구하고, 다항 smooth-min `min(dA, dB) − h²·r/4 < 0`(h = max(r − |dA − dB|, 0)/r)인 칸을 채운다. 두 덩어리가 모두 r 안에 있는 오목한 자리만 메워지고, 한 덩어리 둘레는 바뀌지 않는다. 그다음은 지금과 같다(흐림, 0.5 등고선, 가장 긴 선).
- `--side both`: 쌍 이름에 그룹과 같은 `.left`·`.right`를 붙인다. 두 쪽을 합친 그룹은 두 쪽 쌍을 모두 쓴다.
- 관 끝 `caps: [시작, 끝]`: 끝 고리 밖으로 둥근 끝(돔)을 붙인다. 값은 돔 깊이 ÷ 끝 고리 평균 반지름(0이면 평평, 1이면 반구). 축 접선 방향으로 고리 4개(각 22.5°·45°·67.5°·85°)를 줄여 가며 더한다. 기본값은 0(지금과 같음).
- 반지름, 쌍, 돔 깊이는 모두 파일 몫이다. 도구는 어느 덩어리를 이을지 모른다. `blend`가 있는 그룹을 쓰는데 배율(`scale`)이 없으면 오류.
- `mass --json`의 `blend`: 그룹마다 채운 칸 수(픽셀). 메움이 0이면 쌍이 r보다 멀리 떨어져 있다는 뜻이다.
- `mass --landmarks 그림파일`: 관절과 덩어리 파일 `marks`의 픽셀을 그림 파일 기준점으로 넣는다 (같은 이름은 옮김). 규칙 `check`의 `lm:` 기준점(턱처럼 관절이 아닌 점 포함)을 그림마다 스크립트로 찍지 않게 한다.
- 스펙: Must 관절 이음 덩어리의 확장(이음새 전반), 단계 I2 (진단 2026-12-17, 총사령관 ①안).

#### D-24 몸 메시: 자세와 윤곽선 (2026-12-17 확정, 스펙 v3.1.0)
덩어리(관·타원체, D-17·D-21·D-23)를 다듬어도 몸통이 상자, 팔다리가 호스로 읽혔다 (포효 그림 네 판, 2026-12-17). 사람 몸 굴곡(어깨 이음, 쇄골, 겨드랑이, 무릎, 근육 덩어리)은 근사로만 나온다. 시험(저장소 밖)에서 CC0 몸 메시를 체형 변형 → 기존 골격 방향으로 스키닝 → 같은 카메라로 투영하자 한 판 2초 안, 같은 입력 같은 PNG로 사람 몸 윤곽이 나왔다.

| 선택지 | 장점 | 단점 |
|---|---|---|
| A. 덩어리 계속 (체형 슬라이더만 추가) | 도구 변경 작음 | 관·타원체 근사라 상자 몸통·호스 팔다리가 남음 |
| **B. 외부 몸 메시 + 변형 목표 + 선형 스키닝, 보이는 윤곽 모서리를 선으로 (채택)** | 사람 몸 모양이 자산에서 옴, 체형은 변형 목표 비율, 자세 파일·`curve`·`place`·`check` 그대로 | 메시 자산이 필요(저장소 밖), 근육선·얼굴은 따로 |
| C. 메시를 직접 만듦 (조각·생성) | 자산 의존 없음 | 범위 밖 (3D 모델링), 품질을 보장 못함 |

- 몸 파일 `drawsmith.bodymesh/1` (스킬 파일, 경로는 이 파일 기준):
  - `mesh: {"obj": 경로, "groups": [이름...]}`: OBJ의 `v`·`g`·`f`만 읽는다. 고른 묶음의 면만 쓴다.
  - `targets: [{"file": 경로, "weight": 수}]`: 정점별 이동 파일(`# ` 주석, 줄마다 `정점 dx dy dz`)을 값만큼 더한다. 순서대로 더하므로 결과는 순서와 무관.
  - `rig: {"skeleton": 경로, "weights": 경로}`: 골격 JSON(`joints`: 이름 → 정점 번호 목록, 위치는 변형 뒤 정점 평균. `bones`: 이름 → `head`·`tail`·`parent`)과 가중치 JSON(`weights`: 뼈 → [[정점, 값]...]).
  - `place: {"joint": 골격 관절, "at": 메시 관절, "unit": 메시 단위 / H}`: 메시를 H 단위로 줄이고 메시 관절을 drawsmith 관절 자리에 놓는다.
  - `aim: [{"bone": 뼈, "dir": 식, "roll": 식(선택)}]`: 부모부터 차례로, 뼈(head→tail)를 `dir` 방향으로 최소 회전해 맞춘다. `roll`이 있으면 그다음 뼈 축 둘레로 돌려 뼈의 쉬는 자세 앞(+z)을 `roll`에 맞춘다. 식은 덩어리 파일과 같은 식(관절 이름, `turn`, `side` 등). `{side}`가 든 항목은 `left`·`right` 두 번 펼치고 `{S}`는 `sides`(예: `{"left": "L", "right": "R"}`) 값으로 바꾼다.
  - aim 항목 `at`·`stretch` (선택, 2026-12-17): `at`(점 식)이 있으면 맞춘 뒤 뼈 머리를 그 점으로 옮긴다(자식 뼈가 따라옴). `stretch`(점 식)가 있으면 뼈 머리에서 그 점까지 닿게 뼈의 쉬는 자세 방향으로만 늘이거나 줄인다. 늘임은 이 뼈와, 맞추지 않은(aim이 없는) 자손 뼈의 정점에만 쓰고 자식 뼈 자세에는 물려주지 않는다. `tail`(메시 관절 이름)이 있으면 뼈 끝 대신 그 관절을 써서 맞추고 늘인다 (뼈가 두 토막인 넓적다리·팔: 첫 토막 머리부터 다음 관절까지). 메시 자산과 골격의 비례가 달라도 무릎·발목·팔꿈치가 관절 자리에 온다.
  - `scale: [{"bone": 뼈, "factor": 수}]`: 그 뼈와 자손 뼈 가중치만큼 정점을 자세 잡힌 뼈 머리 둘레로 키운다 (머리 배율 같은 데포르메).
  - 값(목표 비율, 배율, 맞출 뼈)은 모두 스킬 파일 몫이다. 도구는 어느 뼈가 머리·팔인지 모른다.
- 명령 `body <체형> <자세> <몸파일> [--view --scale --origin|--fit --pad --style] -o <메시파일>`: 골격 계산은 `skeleton`과 같고 카메라·origin도 같게 정한다(`--fit`은 관절 기준). 결과 `drawsmith.mesh/1`: `camera`(skeleton과 같은 형식), `vertices`(H 단위, 소수 6자리), `faces`, `bones`(이름 목록), `vertex_bone`(정점마다 가중치가 가장 큰 뼈 번호).
- 명령 `outline <메시파일> [--tol H] [--min-px PX] -o <폴리곤파일>`: 면을 깊이(면 평균) 순으로 2배 해상도에 칠해 면 번호 버퍼를 만들고, 앞면·뒷면이 갈리는 모서리(열린 가장자리 포함) 중 세 점 가운데 둘 이상이 보이는 것을 고른다(보임 = 그 칸이 빈칸이거나 칸 깊이가 모서리 깊이 + `tol` 안). 고른 모서리를 꼭짓점으로 이어 폴리선을 만든다(갈림길에서 끊음).
  - 결과 `drawsmith.polygons/1`: `silhouette`(가장 큰 바깥 윤곽, 닫힘), `line/<n>`(폴리선, `closed`, `kind`: `outer`(한쪽이 빈칸)·`inner`, `bone`: 가장 많은 정점의 뼈). 폴리곤 파일 항목에 `closed: false`를 허용하고 `curve`의 선 출처가 열린 선을 받게 한다.
  - 정렬과 번호는 결정적이다 (길이 내림차순, 같으면 첫 점 좌표).
- 근육 경계선(표면 굽은 곳의 선)과 얼굴 교체는 다음 작업이다. 메시 얼굴은 스킬이 쓰지 않을 수 있게 `mesh.groups`·면 범위로 고른다.
- 모듈 `drawsmith/figure/bodymesh.py`(형식 읽기, 변형, 스키닝), `drawsmith/figure/meshline.py`(윤곽선). 단계 I1·I2.

## Layer Structure
| 층 | 책임 | 의존 가능 |
|---|---|---|
| core | 벡터·쿼터니언, 스플라인, 해시, ID, 양자화, 선이 닿는 범위 | 없음 |
| skeleton | 골격·자세 입력 형식, 곡선 위 배치, 두 마디 IK, 순운동학, 덮어쓰기 | core |
| geometry | 카메라 투영, 2D 도형, 폴리곤 클리핑·합집합, 기하 연산(거리, 각도, 볼록 껍질, 포함) | core |
| drawing | 그림 파일 형식, 선·지우개 획·기준점·레이어 편집, 출처 | core |
| render | 래스터라이저, 브러시, 지우개 적용, 종이, 레이어 합성, 라벨, 시트 배치 | core, drawing |
| check | 측정식 평가, 규칙 파일 평가, 리포트 | core, geometry, drawing, figure |
| figure | 덩어리 식·관 덩어리·바깥선 합치기, 곡선 도우미와 굽음 측정, 선 계획 평가 (D-17) | core, geometry |
| io | 파일 읽기·검증, BVH 가져오기, 명령 묶음 | core, skeleton, drawing, figure |
| regress | 이미지 회귀 | core, drawing, render |
| cli | 명령 진입점 | 모든 층 |

- check는 render에 의존하지 않는다. 픽셀이 아니라 그림 파일 데이터로 판정한다.
- 도구의 어느 층도 체형, 자세, 규칙 값을 갖지 않는다.

## Module Map
| Module | Path | Responsibility | Key Files |
|---|---|---|---|
| core | `drawsmith/core/` | 수학, 해시, ID, 양자화, 선이 닿는 범위 | `vec.py`, `quat.py`, `spline.py`, `ids.py`, `quant.py`, `reach.py` |
| skeleton | `drawsmith/skeleton/` | 골격·자세 입력과 계산 | `schema.py`, `solve.py`, `ik.py` |
| geometry | `drawsmith/geometry/` | 투영, 도형, 클리핑, 기하 연산 | `camera.py`, `shape2d.py`, `clip.py`, `measure2d.py` |
| drawing | `drawsmith/drawing/` | 그림 파일과 편집, 출처 | `document.py`, `edit.py`, `provenance.py` |
| render | `drawsmith/render/` | 래스터화, 브러시, 지우개, 합성, 출처 픽셀 계산, 시트 | `raster.py`, `brush.py`, `eraser.py`, `paper.py`, `compose.py`, `trace.py`, `sheet.py` |
| check | `drawsmith/check/` | 측정식, 규칙 파일 평가, 리포트 | `expr.py`, `rules.py`, `report.py` |
| figure | `drawsmith/figure/` | 덩어리, 곡선, 선 계획 (D-17), 부위 템플릿 (D-22), 몸 메시 (D-24) | `mass.py`, `outline.py`, `curve.py`, `curves.py`, `template.py`, `bodymesh.py`, `meshline.py` |
| io | `drawsmith/io/` | 파일 읽기·검증, BVH, 명령 묶음, 화풍 체형 변형 | `files.py`, `bvh.py`, `batch.py`, `style.py` |
| regress | `drawsmith/regress.py` | 이미지 회귀 | — |
| cli | `drawsmith/cli.py` | 명령 | — |
| data | `data/` | 번들 폰트 | `fonts/` |
| tests | `tests/` | 단위, 결정성, 국소성, 회귀 | `baselines/` (고정 선 묶음) |
| docs | `docs/` | 스펙, 강평 기록, 스파이크 기록 | `Specs-Drawsmith.md`, `critiques/`, `spikes/` |
| archive | `archive/croquis-prototype/` | 시제품과 시트 01·05·08·09 | 수정하지 않음 |
| spikes | `spikes/` | 설계 검증용 실험 코드 | `sp3_locality.py`, `sp7_2d_masses.py` |

- 코드 구조는 위 표와 같다 (t35에서 정리, 2026-12-14). 아직 빈 패키지(`skeleton/`, `check/`)와 미구현 파일은 해당 작업에서 채운다.

## 명령 (CLI)
| 명령 | 용도 |
|---|---|
| `drawsmith new <그림 파일> --size W H [--paper] [--layer ID[:hidden]...] [--force]` | 빈 그림 파일 만들기 |
| `drawsmith skeleton <골격 파일> <자세 파일> [--view] [--scale PX] [--origin X Y \| --fit W H] [-o 파일] --json` | 관절 3D 위치, 화면 좌표, 깊이, 단축 비율, 픽셀 좌표 (D-03, D-17) |
| `drawsmith mass <체형 파일> <자세 파일> <덩어리 파일> [--view] [--scale] [--origin \| --fit W H] [--side] -o <폴리곤 파일> [--corners DEG [--merge PX]] --json` | 덩어리 바깥선, 무게중심 (D-17) |
| `drawsmith curve <선 계획 파일> [-o 선 파일] [--add 그림 파일] [--polygons 파일] [--only 접두어] [--corners DEG [--merge PX]] [--tries] --json` | 선 계획 → 선과 굽음 측정 (D-17) |
| `drawsmith body <체형 파일> <자세 파일> <몸 파일> [--view] [--scale] [--origin \| --fit W H] [--style] -o <메시 파일> --json` | 몸 메시 자세 (D-24) |
| `drawsmith outline <메시 파일> [--tol H] [--min-px PX] -o <폴리곤 파일> --json` | 메시 보이는 윤곽 폴리선과 실루엣 (D-24) |
| `drawsmith project <점 파일> --view <시점> --json` | 임의 3D 점 투영 |
| `drawsmith shape <도형 파일> --json` | 중심선 + 굵기 표 → 윤곽 폴리곤 (D-01) |
| `drawsmith clip <선 파일> --inside \| --outside <폴리곤 파일...> --json` | 폴리곤 클리핑 (D-08) |
| `drawsmith slice <폴리곤 파일> [--id ID...] (--y \| --x \| --every PX \| --line X1 Y1 X2 Y2) --json` | 폴리곤 단면, 폭 (D-17) |
| `drawsmith stroke add <그림 파일> <선 파일 \| -> \| remove <그림 파일> <선 ID...>` | 선 넣기, 빼기 |
| `drawsmith erase <그림 파일> --stroke <ID...> \| --prefix <접두어> \| --path <획 파일 \| -> --json` | 선·지우개 획 빼기, 지우개 획 넣기 (D-15) |
| `drawsmith landmark set <그림 파일> <이름> X Y` | 기준점 |
| `drawsmith apply <그림 파일> <명령 파일>` | 명령 묶음 적용 (D-16) |
| `drawsmith render <그림 파일> [--layers] -o <png>` | 렌더, 소요 시간 리포트 |
| `drawsmith measure <그림 파일> <측정식> --json` | 측정 (D-10) |
| `drawsmith check <그림 파일> <규칙 파일·폴더> --json` | 규칙 파일 평가 (D-10) |
| `drawsmith trace <그림 파일> <선 ID> \| --at X Y` | 출처 조회 (D-11) |
| `drawsmith diff <a.png> <b.png>` | 차이 이미지, 바운딩 박스, 픽셀 수 |
| `drawsmith regress [그림 폴더] [--baselines 기준 폴더] [--candidates 후보 폴더] [--update] [--approve]` | 이미지 회귀와 기준 갱신 (D-12) |
| `drawsmith import-bvh <파일> --frame N --map <대응 파일>` | 레퍼런스 자세 가져오기 (D-14) |
| `drawsmith sheet <그림 파일·PNG...> -o <png> [--try 선 파일] [--crop] [--around PX] [--cols] [--width] [--marks DEG [--merge PX]]` | 시트 배치, 시도 선 비교 (D-17) |

- 없앤 명령: `edit`(스킬이 `erase --prefix`와 `stroke add`로 함), `rules --md`(규칙 목록은 스킬 몫).

## Dependency Graph
```mermaid
graph TD
  subgraph 스킬 폴더
    body[체형 파일]
    pose[자세 파일]
    rulef[규칙 파일]
    base[기준 이미지]
  end
  body --> SK[skeleton]
  pose --> SK
  SK --> CAM[geometry.camera]
  CAM -->|관절 픽셀 좌표, 깊이, 단축| A((아트 담당))
  A -->|중심선 + 굵기 표| SH[geometry.shape2d]
  SH -->|윤곽 폴리곤| A
  A -->|선, 폴리곤| CL[geometry.clip]
  CL -->|보이는 조각| A
  A -->|stroke, erase, landmark, apply| D[drawing 그림 파일]
  D --> R[render]
  R --> png[잉크 / 라벨 / 종이 → PNG]
  D --> CH[check]
  rulef --> CH
  CH --> rep[report.json]
  D --> RG[regress]
  base --> RG
  R --> RG
```

## File Role Index
파일을 추가하는 구현 담당이 채운다.

| File | Path | Role | Dependencies |
|---|---|---|---|
| sdf_raymarch_bench.py | `spikes/` | SDF 광선 행진 속도 측정 (이전 D-01 A안 근거, B안 채택 후 기록용) | numpy, Pillow |
| requirements.lock | `/` | 고정 렌더 환경 버전 (D-06) | — |
| env.py | `drawsmith/` | 실행 환경이 requirements.lock과 같은지 검사 (`python3 -m drawsmith.env`) | numpy, Pillow (없어도 동작) |
| cli.py | `drawsmith/` | 명령 진입점 (`python3 -m drawsmith`). 명령 표의 v2.0.0 명령 17개 인자를 정의. `new`, `stroke add/remove`, `landmark set`, `apply`, `erase`, `render`, `skeleton`, `shape`, `clip`, `measure`, `check`, `trace`, `regress` 실행, 나머지는 미구현(종료 코드 3). `check` 위반·측정 실패는 종료 코드 4 | argparse, drawing, io.batch, render.compose, check, regress |
| __main__.py | `drawsmith/` | `python3 -m drawsmith` 실행용 | cli |
| `__init__.py` | `drawsmith/{core,skeleton,geometry,drawing,render,check,io}/` | 층별 패키지. 책임과 의존 가능 층을 docstring에 적음 | — |
| provenance.py | `drawsmith/drawing/` | 선 출처 조회의 데이터 부분 (D-11, t22). ID로 선·지우개 획 찾기, 종류·레이어·순서·보임·`source` 붙이기. `find`, `record` | drawing.document |
| ids.py | `drawsmith/core/` | 선 ID 만들기·검사(권장 형식), 선 ID와 패스 번호로 시드와 난수 생성기 만들기 (blake2b → PCG64). 시드는 공백 없는 문자열(최대 200자)이면 만든다 (t21에서 단계 검사를 뺌) | numpy |
| quant.py | `drawsmith/core/` | 좌표를 1/1024 픽셀 단위로 양자화 | numpy |
| reach.py | `drawsmith/core/` | 선이 닿는 범위 (D-07, t26). 흔들림 조절점(난수 순서는 브러시와 같음), 최대 비켜남 + 반지름 + 안티에일리어싱. 편집 `bbox`와 출처 조회 거르기가 같이 씀. `stroke_reach`, `item_reach`, `wobble_knots`, `JITTER_WIDTH_GAIN_MAX` | numpy, core.ids |
| vec.py | `drawsmith/core/` | 3D 벡터 도구 (단위 벡터, 내적·외적, 수직 성분, 각도). 길이 0·NaN은 오류 | numpy |
| quat.py | `drawsmith/core/` | 쿼터니언 (w, x, y, z)과 해부학 축 회전 `from_anatomical(flex, abduct, twist)`. 로컬 +y가 뼈 방향, flex=x축, abduct=z축, twist=y축, 합성 R_flex·R_abduct·R_twist | numpy, core.vec |
| spline.py | `drawsmith/core/` | 동세 곡선 `Spline3`. 구심 Catmull-Rom(제어점을 지나고 고리 없음), 호 길이 비율로 위치·접선 조회 | numpy, core.vec |
| camera.py | `drawsmith/geometry/` | 직교 카메라 투영 `Camera(yaw, pitch, target)` (D-02). 시점 이름 7개 → 기본 각도, 화면 좌표(u 오른쪽, v 위)와 깊이, 단축 비율, 픽셀 좌표(y 아래). 화면 좌우는 이 파일 안에서만 계산 | numpy, core.vec |
| sp4_curve_placement.py | `spikes/` | 곡선 위 배치 비교 (SP-4, t10). 호 길이 비율과 뼈 길이 방식의 뼈 길이 오차, 곡선과 거리, 꺾임, 연속성. 기록용 | numpy, Pillow, core.spline |
| sp6_contrapposto_look.py | `spikes/` | 콘트라포스토 1장 생김새 확인 (SP-6) | numpy, Pillow |
| sp7_2d_masses.py | `spikes/` | 콘트라포스토 1장을 투영 관절 + 2D 덩어리 + 폴리곤 가림으로 그림 (SP-7). 기록용 | numpy, Pillow, sp6_contrapposto_look |
| sp5_raster_bench.py | `spikes/` | 선 래스터라이저 loop/batch 속도 비교 (SP-5, D-05 근거) | numpy, Pillow, core.ids, core.quant |
| raster.py | `drawsmith/render/` | 선 래스터라이저 (D-05). 거리 → 덮임 비율, 꼭짓점별 굵기·진하기 보간, 선 안은 최댓값·선끼리는 투과율 곱. `InkCanvas`, `rasterize`, `stroke_coverage` | numpy, core.quant |
| brush.py | `drawsmith/render/` | 브러시 (D-05). 선 하나를 패스 목록으로 풂: 끝 가늘어짐, 불규칙 필압 떨림, 여러 번 긋기, 흔들림. 닿는 범위(브러시 검사 후 `core.reach`). `check_brush`, `expand_stroke`, `reach`, `pressure_profile` | numpy, core.ids, core.reach |
| brush_specimen.py | `spikes/` | 브러시 견본 시트 (t21 확인용). 설정별 줄, 선 ID만 다른 곡선 묶음, 필압 떨림 그래프. 기록: `docs/spikes/2026-12-14_t21_brush_specimen.png` | numpy, Pillow, render.brush, render.raster |
| raster_specimen.py | `spikes/` | 래스터라이저 선 견본 시트와 시제품 방식 비교 그림 (t05 확인용). 필압 줄은 선 ID 난수로 만든 임시 불규칙 필압 | numpy, Pillow, core.ids, render.raster |
| paper.py | `drawsmith/render/` | 종이 (D-07). 바탕색과 `paper.seed` 난수의 가우시안 결. `paper_rgb`, `paper_seed` | numpy |
| compose.py | `drawsmith/render/` | 그림 파일 렌더 (D-04, D-07, t23). 보일 레이어, 브러시 키 검사, 레이어별 잉크와 투과율 합성, 라벨(번들 폰트), 종이 합성(지운 자국 포함), 단계별 소요 시간, 레이어 안 선·지우개 획 `order` 순서 처리. `render`, `render_ink`, `save` | numpy, Pillow, drawing.document, render.brush, render.paper, render.raster |
| eraser.py | `drawsmith/render/` | 지우개 획 적용 (D-15, t34). 덮임 × 세기, `잉크 × (1 − 덮임 × 세기)`, 지운 자국(`MARK_LIFT`). `coverage`, `erase`, `mark_coverage`, `apply_marks` | numpy, render.raster |
| trace.py | `drawsmith/render/` | 선 출처 조회의 픽셀 계산 (D-11, t22). `drawsmith trace` 본체. 덮은 지우개 획(픽셀 겹침), `--at` 선별 잉크 나누기. 닿는 범위 박스로 먼저 거름. `trace_id`, `trace_at` | numpy, drawing.provenance, render.brush, render.compose, render.eraser, render.raster |
| render_specimen.py | `spikes/` | 렌더 견본 (t23 확인용). 1500×2000 그림 파일(레이어 3개, 종이 질감, 라벨, 시험용 선 181개)을 `drawsmith render`로 3회 그려 픽셀 비교와 단계별 시간 출력. 기록: `docs/spikes/2026-12-14_t23_render_specimen.png` (절반 크기) | numpy, drawing |
| fixture.py | `drawsmith/render/` | 고정 선 묶음 (M0 결정성·회귀 검사 대상). 무작위 값은 선 ID 난수에서만 나옴 | numpy, core.ids, render.raster |
| regress.py | `drawsmith/` | 이미지 회귀 검사와 기준 갱신 (D-12). `drawsmith regress` 본체. 고정 선 묶음 또는 그림 폴더의 `*.drawing.json`을 검사 대상으로, 짝 없는 기준 이미지 알림. `drawing_cases`, `check`, `update`, `approve`, `run` | numpy, Pillow, env, drawing.document, render.compose, render.fixture |
| test_regress.py | `tests/` | 기준 이미지 저장·비교·승인 흐름 검사와 실제 회귀 검사 (t07). 그림 폴더 검사 (t37): 대상 고르기, 렌더·해시, 같은 폴더·따로 둔 기준 폴더, 짝 없는 기준, 후보 폴더 위치, 인자 오류, 깨진 그림 파일 | unittest, numpy, Pillow, cli, drawing, regress, render.compose |
| sp3_locality.py | `spikes/` | 국소성 스파이크 (SP-3). 팔꿈치 각도 변경 시 몸 전체 SDF·이분법 보정·부위별 광선 행진의 영역 밖 차이 비교. B안 근거, 기록용 | numpy, Pillow |
| test_core_math.py | `tests/` | core 수학 검사 (t13). 회전이 로드리게스 공식과 같음, 해부학 축 방향, twist가 뼈 방향 유지, 곡선이 제어점 통과·호 길이 등간격·고리 없음, 잘못된 입력 오류 | unittest, numpy, core.vec, core.quat, core.spline |
| shape2d.py | `drawsmith/geometry/` | 도형 파일 `drawsmith.shape/1` 검사(오류에 JSON 경로)와 윤곽 폴리곤 (D-01, t32). 구심 Catmull-Rom 축, PCHIP 굵기 보간, 끝 뚜껑, 접힘 경고. `GeometryError`, `parse_shape_file`, `outline`, `widths_at` | numpy, core.spline, core.quant |
| clip.py | `drawsmith/geometry/` | 폴리곤 파일 읽기, 짝홀 포함 검사, 폴리라인·선 클리핑(조각 ID, 점별 값 보간, 호 길이 구간), 폴리곤 합집합 (D-08, t32), 단면 (t46). `read_polygons`, `contains`, `clip_polyline`, `clip_stroke`, `union`, `slice_polygon` | numpy, core.quant, geometry.shape2d |
| test_shape_clip.py | `tests/` | 도형·클리핑·합집합 검사 (t32). 직선 윤곽 넓이, 축 진행 방향 좌우, 뚜껑, 굵기 보간 넘침 없음, 곡선 축, 접힘 경고, 결정성·양자화, 입력 오류 위치, 안·밖 조각, 여러 폴리곤, 조각의 키·보간·구간, 그림 파일에 넣기, 합집합 넓이·구멍·떨어진 폴리곤, CLI `shape`→`clip`과 오류 종료 코드 | unittest, numpy, cli, drawing, geometry |
| test_camera.py | `tests/` | 카메라 투영 검사 (t17). 정면에서 인물 왼쪽이 화면 오른쪽, 향한 쪽이 가까움, 시점별 단축 비율, 축 직교·오른손 좌표, SP-6 카메라와 같음, 잘못된 입력 오류 | unittest, numpy, geometry.camera |
| measure2d.py | `drawsmith/geometry/` | 2D 측정 연산 (D-10, t24). 거리, 점과 직선 사이 부호 있는 거리, 방향각·사이각, 호 길이 위치, 가중 중심, 볼록 껍질, 넓이, 포함, 겹친 넓이(합집합으로 계산), 바운딩 박스 | numpy, geometry.clip |
| expr.py | `drawsmith/check/` | 측정식 평가 (D-10, t24). `measure` 본체이자 규칙 `measure` 평가기. 연산 16개, 점·점 묶음·다각형 참조, 오류에 식 안 JSON 경로, 근거 기준점·선 ID | numpy, geometry.measure2d |
| rules.py | `drawsmith/check/` | 규칙 파일 `drawsmith.rule/1` 읽기·검사(오류에 파일:JSON 경로)와 판정 (D-10, t24). `load_rules`, `check`, `evaluate_rule` | check.expr, check.report, geometry.camera |
| report.py | `drawsmith/check/` | 판정 라벨(시트용 한 줄)과 판정별 개수 (D-10, t24) | — |
| test_check.py | `tests/` | 측정·규칙 검사 (t24). 연산과 참조, 숨긴 레이어, 결정성, 오류 위치, 통과·위반·해당 없음·오류, 시점 덮어쓰기, 교차 검증 경고, 폴더 읽기·ID 중복, 그림 파일 `view` 키, CLI 결과와 종료 코드 | unittest, cli, check, drawing |
| document.py | `drawsmith/drawing/` | 그림 파일 형식 `drawsmith.drawing/1` (D-04). 검사(오류에 JSON 경로), 읽기, 원자적 쓰기, 같은 내용 같은 바이트, 바운딩 박스(닿는 범위 포함), 다음 `order` | json, core.reach |
| edit.py | `drawsmith/drawing/` | 선 넣기(`order` 매김, ID 중복 오류)·빼기, 지우개 획 넣기(`add_erasers`), ID·접두어로 선·지우개 획 빼기(`erase_items`), 기준점, 레이어 더하기·보임 설정. 바뀐 ID와 바운딩 박스를 돌려줌 | drawing.document |
| batch.py | `drawsmith/io/` | 명령 묶음 `drawsmith.commands/1` (D-16). 사본에 모두 적용한 뒤에만 저장. 지우개 명령 `erase.ids`·`erase.prefix`·`erase.add`, 선 계획 `curves.add` (D-17) | drawing, figure.curves |
| mass.py | `drawsmith/figure/` | 덩어리 파일 `drawsmith.masses/1` (D-17). 식 평가기, 관 덩어리(축 베지어, 단면표, 볼록), 타원체, 관절 이음 `joint`(D-21), 그룹 바깥선(`blend` 매끈한 합침, D-23), 관 `caps`, `fit`, `balance` | numpy, figure.outline, geometry.measure2d |
| template.py | `drawsmith/figure/` | 부위 템플릿 `drawsmith.template/1` (D-22, t53). 부위 3D 틀(덩어리 파일 식), 타원체 겉면 점 보간, 투영, 등진 쪽 빼기 → 그림 선 | numpy, figure.mass |
| bodymesh.py | `drawsmith/figure/` | 몸 파일 `drawsmith.bodymesh/1` (D-24, t57). OBJ·변형 목표·골격·가중치 읽기, 놓기, aim·roll, 선형 스키닝, 부위 배율 → `drawsmith.mesh/1` | numpy, figure.mass |
| meshline.py | `drawsmith/figure/` | 메시 윤곽선 (D-24, t58). 면 번호 버퍼(깊이 순 칠하기), 앞·뒷면 경계 모서리 보임 판정, 꼭짓점 잇기, 겉·안 나누기, 실루엣 | numpy, Pillow, geometry.camera, figure.outline |
| outline.py | `drawsmith/figure/` | 다각형 여러 개를 마스크로 합쳐 가장 큰 등고선 (marching squares). `band_distance`·`smooth_fill`: 쌍별 매끈한 합침 (D-23) | numpy, Pillow |
| curve.py | `drawsmith/figure/` | 곡선 도우미: 다시 표본, 평활, 에르미트 잇기, 펴기(`fair`), 빛 방향 굵기, 굽음 측정(`bend`, `reversals`, `join_deg`), 꺾인 자리(`corners`), 닫힌 선 자르기·바꾸기·모서리 다리(`bridge`) | numpy, geometry.measure2d |
| curves.py | `drawsmith/figure/` | 선 계획 `drawsmith.curves/1` 평가와 리포트, 탐색 후보 펼치기 `expand_tries` (D-17) | figure.curve, geometry.clip |
| test_figure.py | `tests/` | 인물 계산 명령 검사. 합집합 바깥선, 굽음 측정, 모서리 다리, `skeleton --fit`, `mass`·`balance`, `curve` 모양·리포트·`--add` 바꿈·`--polygons`, `sheet --try`, 꺾인 자리(`corners`, `--corners`, `--marks`), 탐색 후보(`--tries`), `curves.add`, 측정식 `bend`·`reversals`·`join`, 오류 | unittest, cli, figure, check.expr, io.batch |
| test_bodymesh.py | `tests/` | 몸 메시 검사. 시험 원기둥(뼈 둘)으로 놓기·aim·{side} 펼치기·배율·변형 목표, 윤곽선 폭과 결정성, 겹침 선, 폴리곤 파일 열린 선과 `curve` 선 출처, 오류 위치 | unittest, cli, geometry.clip |
| test_drawing.py | `tests/` | 그림 파일 검사 (t36). 검사 오류 위치, 저장·읽기 왕복과 같은 바이트, ID 중복 거부, `order`, 명령 묶음 전부 아니면 없음, CLI `--json` | unittest, drawing, io.batch, cli |
| test_brush.py | `tests/` | 브러시 검사 (t21, AC "필압 떨림"). 같은 ID 같은 값, 다른 ID 다른 모양, 자기상관에 주기 없음·봉우리 간격 제각각, 꼭짓점 수와 무관, 패스별 차이와 진하기 나눔, 끝 가늘어짐, 키 검사, 권장 형식 밖 ID의 시드 | unittest, numpy, core.ids, render.brush, render.raster |
| test_render.py | `tests/` | 렌더 검사 (t23, AC "결정성"). 2회 렌더와 별도 프로세스 같은 픽셀, 숨긴 레이어, `--layers`, 브러시 키 오류 경로, 브러시 없으면 래스터라이저와 같음, 라벨·종이가 잉크를 안 바꿈, 잉크 국소성, CLI 리포트 | unittest, numpy, Pillow, cli, drawing, render.compose, render.paper, render.raster |
| test_eraser.py | `tests/` | 지우개 검사 (t34, AC "지우개 획"). 지난 부분만 연해지고 그 밖은 같은 값, 2회 렌더 같은 픽셀, 세기 공식, 대상 레이어만, 먼저 그은 선만, 지운 자국은 종이만, 넣기 오류 위치, ID·접두어 빼기, 부위 빼기 국소성, 명령 묶음, CLI `erase` | unittest, numpy, cli, drawing, io.batch, render |
| test_trace.py | `tests/` | 출처 조회 검사 (t22, AC "출처 조회"). 출처·레이어·덮은 지우개 획, 먼저 그은 지우개·다른 레이어·박스만 겹침은 제외, `--at` 선별 잉크 합이 렌더 잉크와 같음, 숨김 레이어, 캔버스 밖, CLI, 덮임이 닿는 범위 박스 안, 거른 결과와 안 거른 결과가 같음 | unittest, numpy, cli, drawing, render.trace |
| schema.py | `drawsmith/skeleton/` | 골격 객체 `drawsmith.skeleton/1`과 자세 파일 `drawsmith.pose/1` 검사 (D-03, t15). 오류에 JSON 경로. 관절 번호·기준 자세 오프셋·관절 로컬 축·IK 사슬로 바꾼 `Skeleton`, 관절 번호로 바꾼 `Pose`. `SkeletonError`, `parse_body`, `parse_skeleton`, `parse_pose` | numpy |
| solve.py | `drawsmith/skeleton/` | 골격 계산 (D-03 계산 규칙, t16). 부모부터 한 번 훑으며 곡선 위 배치(뼈 길이 유지, SP-4) → IK → 로컬 회전 → overrides. 결과 `Solved`(3D 위치, 월드 회전, IK 거리, 경고). `solve`, `place_on_curve`, `local_angles` | numpy, core.quat, core.spline, skeleton.ik, skeleton.schema |
| ik.py | `drawsmith/skeleton/` | 두 마디 해석적 IK (t16). 뿌리·목표·뼈 길이·pole → 가운데·끝 자리. 닿지 않음, 너무 가까움, pole 나란함을 알림 | numpy |
| files.py | `drawsmith/io/` | 골격 파일(체형 파일 또는 골격 객체)과 자세 파일 읽기 (t15). `load_skeleton`, `load_pose` | json, skeleton.schema |
| style.py | `drawsmith/io/` | 화풍 파일 `drawsmith.style/1`의 `body`(lengths·sections·values)를 체형 파일 사본에 적용 (D-20, t49). `load`, `apply` | json, fnmatch |
| stick.skeleton.json, stick.pose.json | `tests/fixtures/` | 형식 검사용 막대 골격과 자세 (t15). 체형 값이 아님 | — |
| test_skeleton_solve.py | `tests/` | 골격 계산 검사 (t16, AC "동세 곡선", AC "시점별 단축"). 빈 자세는 기준 자세, 뼈 길이 유지, 곡선 바꾸면 관절이 새 곡선 위, 곡선 짧음·김 경고, 두 갈래 곡선, 곡선 관절은 twist만, IK 목표·pole 쪽·닿지 않음, overrides 축 하나만, 로컬 각도 왕복, CLI JSON·시점별 단축·scale/origin·오류 위치, 별도 프로세스 같은 출력 | unittest, numpy, cli, core.spline, skeleton |
| test_skeleton_schema.py | `tests/` | 골격·자세 입력 검사 (t15). 고정 데이터 읽기, 기준 자세 위치, 관절 로컬 축 직교·기본값, 체형 파일의 나머지 키 무시, 골격·자세 오류 위치, 가동 범위 안 막음, 파일 읽기 오류 | unittest, numpy, io.files, skeleton.schema |
| test_m1_acceptance.py | `tests/` | 도구 M1 검수 (t26). 스펙 도구 검수 기준마다 테스트 하나, 명령을 거쳐 확인. 별도 프로세스 렌더 동일, 브러시 선의 접두어 빼기·넣기 후 `bbox` 밖 차이 0, 정면 왼발 화면 오른쪽, 시점 5개 길이·각도·단축 비율, 곡선만 바꾸면 척추 관절이 새 곡선 위, 출처·레이어·덮은 지우개, 필압 불규칙·ID별·재현, 지우개 지난 곳만 연해짐, 리포트 값·범위·판정·근거, 패키지 안 부위 이름·인체 수치 상수·데이터 파일 없음(폰트 제외)과 투영 기본값 중립 | unittest, numpy, Pillow, cli, core.spline, drawing, render |
| test_determinism.py | `tests/` | 결정성 검사 (AC-1, t06). 2회 렌더 비트 동일, PYTHONHASHSEED 다른 별도 프로세스 동일, 선 ID 시드 고정값과 선별 난수 독립 | unittest, numpy, core.ids, render.raster |

## 위험과 먼저 할 검증 (Spikes)
| ID | 위험 | 검증 방법 | 시점 |
|---|---|---|---|
| SP-1 | 광선 행진 속도 | B안 채택으로 필요 없음 (2026-12-11). 대신 2D 덩어리 + 선 렌더 시간은 M1 render에서 기록 | 취소 |
| SP-2 | 윤곽 벡터화 품질 | B안 채택으로 필요 없음 (2026-12-11). 윤곽이 2D 도형에서 바로 나옴 | 취소 |
| SP-3 | 국소성 | 팔꿈치 각도만 바꾸고 지정 영역 밖 차이 확인 (완료, 2026-12-11). 부위별 계산은 0, 몸 전체 합성은 깊이 값 3만 픽셀 넘게 바뀜. B안의 부위별 2D 덩어리 결정 근거. 기록: `docs/spikes/2026-12-11_sp3_locality.md` | 완료 |
| SP-4 | 곡선 위 배치 | 같은 뼈 길이로 곡선이 바뀔 때 곡선 위 관절이 꺾이지 않고 따라오는지 (완료, 2026-12-14). 호 길이 비율 배치는 뼈가 최대 34% 늘어나고, 뼈 길이 배치는 뼈 길이 오차 0%, 관절이 곡선 위, 굽힘을 바꿔도 튀지 않음. 뼈 길이 배치 채택 (D-03). 기록: `docs/spikes/2026-12-14_sp4_curve_placement.md` | 완료 |
| SP-5 | 선 래스터라이저 속도 | 선 310개, 마디 2.4만 개를 1500×2000에 그림 (완료). batch 0.09초, loop 0.5초, 결과 동일. batch 채택. 기록: `docs/spikes/2026-12-10_sp5_raster.md` | 완료 |
| SP-6 | 생김새 | 콘트라포스토 1장을 시제품과 비교 (완료). 선 방식은 채택, 몸 덩어리는 체형 모델에서 재확인. 기록: `docs/spikes/2026-12-10_sp6_contrapposto.md` | 완료 |
| SP-7 | 2D 덩어리 생김새와 가림 | 콘트라포스토 1장을 투영 관절 + 2D 덩어리 + 폴리곤 가림으로 그려 SP-6과 비교 (완료, 2026-12-11). 비율·역기울기·허리 연결·T자 접합이 읽히고 어깨 부풀림이 사라짐. 렌더 0.84초. B안 유지. 근육·뼈 표지는 체형 파일(t14)에서. 기록: `docs/spikes/2026-12-11_sp7_2d_masses.md` | 완료 |

## Change History
| Date | Changed By | Summary |
|---|---|---|
| 2026-12-10 | 김영훈 | 최초 작성 (D-01 ~ D-14) |
| 2026-12-10 | 김영훈 | SP-6 결과 반영, 승인 |
| 2026-12-11 | 설계 | B안 변경, 승인. D-01 덩어리를 투영 관절 위 2D 덩어리로, D-08 윤곽을 2D 도형 클리핑으로 변경, D-07 근거에 SP-3 추가, D-15 지우개 추가, 3D 모델링을 엔진 밖으로. SP-1·SP-2 취소, SP-3 완료, SP-7 추가 |
| 2026-12-11 | 개발 | D-06 시드 접두값을 `drawsmith-seed`로 변경, M0 기준 이미지 갱신 |
| 2026-12-11 | 아트 | SP-7 결과 반영. B안 유지, 어깨 기준값(관절 1.8H, 바깥 2.0~2.1H) 확정 |
| 2026-12-14 | 설계 | 스펙 v2.0.0 반영: 도구와 아트 담당 스킬 경계. D-01 도형 모양은 스킬, D-03 골격·자세 입력 형식과 계산 명령, D-04 단계 캐시를 그림 파일·레이어로 대체, D-07 국소성을 선 기준으로, D-08 클리핑만 도구, D-09 지면·무게를 스킬로, D-10 측정 연산과 규칙 파일 평가기, D-11 출처는 부르는 쪽이 넣음, D-12 회귀 폴더 지정, D-14 관절 대응 입력, D-16 명령 묶음 추가. 층 구조를 core·skeleton·geometry·drawing·render·check·io로 바꿈 |
| 2026-12-14 | 개발 | t23 렌더 반영. D-04에 렌더 순서·레이어 선택·브러시 키 검사, D-07에 종이·잉크·라벨 합성 값 추가 |
| 2026-12-14 | 개발 | t32 반영. D-01에 도형 파일 형식, D-08에 클리핑·합집합 방식과 조각 형식 추가, File Role Index에 `shape2d.py`·`clip.py`·`test_shape_clip.py` |
| 2026-12-14 | 개발 | t15 반영. D-03에 골격 객체 형식 `drawsmith.skeleton/1`과 자세 입력 검사 규칙, File Role Index에 `schema.py`·`files.py`·고정 데이터·`test_skeleton_schema.py` |
| 2026-12-14 | 개발 | t10 (SP-4) 반영. D-03 `curves`를 뼈 길이 배치로 확정, SP-4 완료 |
| 2026-12-14 | 개발 | t16 반영. D-03에 계산 규칙과 `skeleton` 명령 결과 형식(`--scale`, `--origin` 추가), 사슬 뿌리와 곡선 겹침 금지, File Role Index에 `solve.py`·`ik.py`·`test_skeleton_solve.py` |
| 2026-12-15 | 개발 | t34 반영. D-15에 지우개 획 처리 순서·국소성·선 단위 지우기 범위·지운 자국(`mark`, `MARK_LIFT` 임시 값), D-16 지우개 명령, D-04 예시 `mark`, 명령 표, File Role Index에 `eraser.py`·`test_eraser.py` |
| 2026-12-15 | 개발 | t24 반영. D-04에 선택 키 `view`, D-10에 측정식 문법·규칙 파일 검사·판정 4가지·종료 코드 4, File Role Index에 `measure2d.py`·`expr.py`·`rules.py`·`report.py`·`test_check.py` |
| 2026-12-15 | 개발 | D-10 측정 연산에 `offset`(점과 직선 사이 부호 있는 거리) 추가. 척추 곡선처럼 한쪽으로 휜 정도를 재는 규칙용. File Role Index 연산 13개 |
| 2026-12-15 | 개발 | t22 반영. D-11에 덮은 지우개 획 판정(픽셀 겹침)과 `--at` 잉크 나누기, Module Map·File Role Index에 `render/trace.py`·`provenance.py`·`test_trace.py`. `compose._passes`를 `stroke_passes`로 공개 |
| 2026-12-15 | 개발 | t22 보완. D-11에 `--at` 빠르게 거르기(닿는 범위 박스). `render/brush.py`에 `reach`, `JITTER_WIDTH_GAIN_MAX` |
| 2026-12-15 | 개발 | t37 반영. D-12를 "도구는 그림 파일과 기준 이미지 비교만, 폴더 구조·이름 규칙은 부르는 쪽"으로 바꿈. `--baselines`, `--candidates`, 짝 없는 기준 알림. 명령 표, File Role Index |
| 2026-12-15 | 개발 | t26 반영. D-07 편집 `bbox`에 브러시 닿는 범위 포함 (흔들림 큰 선에서 `bbox` 밖 픽셀이 바뀌던 문제). 닿는 범위 계산을 `render/brush.py`에서 `core/reach.py`로 옮김 (그림 파일 층이 render에 의존하지 않도록). 층 표, File Role Index에 `reach.py`·`test_m1_acceptance.py`. AC-10에 맞춰 카메라 목표점 기본값 (0, 3.75, 0) → 원점, `skeleton` 픽셀 변환 기본값 240 px·(750, 1000) → 1 px·(0, 0) |
| 2026-12-15 | 개발 | D-17 인물 계산 명령 추가 (`mass`, `curve`, `skeleton --fit`, `sheet --try`, `curves.add`, 측정식 `bend`·`reversals`·`join`). 층 표·Module Map·명령 표·File Role Index에 `figure` |
| 2026-12-16 | 개발 | t43 반영. D-17에 꺾인 자리 표시 `mass --corners`, `curve --corners`, `sheet --marks`(`--merge`로 묶는 거리). 명령 표, File Role Index에 `curve.corners` |
| 2026-12-16 | 개발 | t44 반영. D-17 `curve`에 선 계획 `try`와 `--tries`(조합마다 탐색 선). 명령 표, File Role Index |
| 2026-12-16 | 개발 | t45 반영. D-17 `mass --corners`에 `near`(관절과 `marks`), `curve` 선 계획 `bans`와 통과 후보 없음 알림 |
| 2026-12-16 | 설계 | 스펙 v3.0.0 반영 (기록 20261216-2047, 채색 일러스트). 예정 결정 D-18 채움과 색, D-19 명암 도형, D-20 화풍 입력, D-21 관절 이음 덩어리 자리만 추가. 설계는 각 작업 착수 때. 도구·스킬 경계 그대로 |
| 2026-12-16 | 개발 | D-06 고정 렌더 환경에 macOS x86_64(인텔 맥) 추가 (기록 20261216-2236). `requirements.lock` platform을 `Darwin arm64 \| Darwin x86_64`로, `drawsmith.env`가 ` \| `로 나눈 값 중 하나면 일치로 봄 |
| 2026-12-16 | 개발 | t48 반영. D-21 관절 이음 덩어리 확정 (B안 별도 덩어리 `joint`, 고리 돌려 잇기, `stretch`·`fold`·`bones`, 굽힘 각 표, `mass --json` `joints`). File Role Index `mass.py` |
| 2026-12-16 | 개발 | t49 반영. D-20 화풍 입력 확정 (B안 `drawsmith.style/1`의 `body`: lengths·sections·values, `skeleton`·`mass --style`). File Role Index `io/style.py` |
| 2026-12-16 | 개발 | t50 반영. D-17 `curve` `light` 바깥쪽: chain·bridge는 닿는 닫힌 선 기준 (`curve.side_near`). 안쪽으로 휜 열린 선에서 선 자체 감김이 바깥을 거꾸로 잡아 빛 쪽이 굵어지던 문제 |
| 2026-12-16 | 개발 | t51 반영. `mass --side both`, `mass` 식 `turn: [관절, 식]` (관절 월드 회전으로 기준 자세 방향을 돌림)과 `side: [왼쪽 식, 오른쪽 식]`. 덩어리 앞 방향이 자세에 따라 0 벡터가 되던 문제 |
| 2026-12-17 | 설계 | D-22 부위 템플릿 배치 확정 (B: 부위 3D 틀 위 도안을 투영, 겉면 법선으로 안 보이는 쪽 뺌). `place` 명령, `drawsmith.template/1` (t53, 이슈 #68) |
| 2026-12-17 | 설계 | D-23 덩어리 매끈한 합침 확정 (B안: 그룹 `blend` 쌍별 2D smooth-min, 관 `caps` 둥근 끝). 포효 그림 이음새 진단 후속 (t55) |
| 2026-12-17 | 설계 | 스펙 v3.1.0 반영. D-24 몸 메시(외부 CC0 메시 + 변형 목표 + 스키닝, 보이는 윤곽 모서리 → 선) 확정, 명령 `body`·`outline`, 형식 `drawsmith.bodymesh/1`·`drawsmith.mesh/1`, 폴리곤 파일 열린 선 |
| 2026-12-17 | 개발 | t57·t58 반영. `body`·`outline` 구현, File Role Index에 `bodymesh.py`·`meshline.py`·`test_bodymesh.py`, 폴리곤 파일 항목 키 `closed`·`kind`·`bone`과 파일 키 `camera` |
| 2026-12-17 | 개발 | D-24 몸 파일 aim에 `at`·`stretch` 추가: 메시 비례가 골격과 달라 무릎·발이 관절에서 벗어나고 O다리로 보이던 문제 (총사령관 지적). |
| 2026-12-17 | 개발 | spikes/mh: MakeHuman CC0 몸 메시 자산(출처 SOURCES.md), 예시 몸 파일, 채색 시험(paint_spike.py), 몸 점검(measure_body.py)을 저장소 밖 시험 폴더에서 옮김. 명령은 아님 (총사령관 지시: 툴 고정). |
| 2026-12-17 | 개발 | tools/poseeditor: 자세 편집기(골격 풀기·IK·고리 돌리기·몸 메시 스키닝·무게중심·관절 범위·뻗기 도움)를 저장소 밖 시험 폴더에서 옮김. build.py가 체형·화풍·몸 파일·자세 파일로 쪽을 만듦 (총사령관 지시: 툴 고정). |
