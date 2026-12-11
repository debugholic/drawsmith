# Architecture Index
> Last updated: 2026-12-11 | Spec version: v1.3.0 | 상태: 승인 (2026-12-11 승인, B안: 2D 일러스트·3D 모델링 구분, 지우개)

## Overview
Drawsmith는 AI가 명령과 데이터 파일로 조작하는 결정론적 인체 드로잉 엔진이다. 자세는 3D 관절과 시점으로 정의하지만, 그림은 2D 일러스트로 그린다. 3D는 관절 위치와 투영까지만 쓰고, 덩어리·윤곽·선은 투영된 관절을 기준으로 2D에서 만든다. 3D 표면 모델(메시, SDF)은 만들지 않는다. 동세 → 구조 → 윤곽 → 선 4단계를 각각 데이터로 남기고, 직접 만든 선 래스터라이저로 그린 뒤 지우개로 고칠 수 있다. 그린 뒤에는 규칙 엔진이 모든 단계 데이터를 검사한다. 기술 스택은 Python 3.14, numpy, Pillow이고, Pillow는 이미지 입출력과 글자 렌더링에만 쓴다.

---

## 핵심 결정 (Decisions)

### D-01 덩어리 모델: 투영된 관절 위의 2D 덩어리 (2026-12-11 변경)
| 선택지 | 장점 | 단점 |
|---|---|---|
| A. 3D SDF + 광선 행진 (이전 결정) | 가림·단축이 계산으로 정확함 | 3D 모델링을 엔진 안에서 하는 셈. 렌더처럼 보이고 마네킹처럼 읽힘(SP-6). 느림(SP-6 8.5초). 국소성 확보가 어려움(SP-3: 몸 전체 SDF는 영역 밖 깊이 값이 3만 픽셀 넘게 바뀜) |
| **B. 3D 관절 + 시점 → 2D 덩어리** | 화가가 머릿속 3D 구조를 종이에 2D로 잡는 방식과 같음. 광선 행진이 없어 빠름. 덩어리가 부위별 2D 도형이라 국소성이 쉬움 | 앞뒤 가림, 단축, 몸통 연결을 2D 그리기 규칙으로 직접 풀어야 함 |
| C. 전부 2D (시제품) | 단순 | 강평 근본 원인. 스펙 위반 |

**결정: B** (결정 2026-12-11, 스펙 v1.2.0 "2D 일러스트와 3D 모델링 구분").
- 3D로 다루는 것: 관절 위치, 관절 회전(부위 방향 축), 카메라 시점. 이것을 투영해 화면 좌표, 깊이 값(관절별 하나), 부위 축의 단축 비율을 얻는다.
- 2D 덩어리: 부위마다 투영된 두 관절 사이에 놓는 2D 윤곽 도형이다.
  - 굵기 단면 표: 체형 파일이 부위 길이 방향 위치마다 앞·뒤·안·바깥 굵기를 준다. 시점에 따라 보이는 두 굵기를 골라 윤곽 좌우 폭으로 쓴다. 이것이 비대칭 윤곽이다(강평 문제 3).
  - 단축: 부위 축이 카메라를 향할수록 투영 길이가 짧아진다. 끝단 단면(타원)이 보이고 윤곽이 겹친다(강평 문제 4).
  - 몸통: 흉곽·허리·골반을 세 개의 2D 도형으로 두고, 허리 도형은 흉곽과 골반의 기울기와 회전 차이에서 휘어짐을 계산해 둘을 잇는다(강평 문제 1). 한쪽이 기울면 허리 도형이 반응한다.
  - 관절: 접히는 쪽은 윤곽을 겹쳐 주름을 만들고, 펴지는 쪽은 둥글게 이어 붙인다.
- 앞뒤 가림: 덩어리마다 깊이 값(투영된 두 관절 깊이의 보간)을 갖는다. 그리는 순서는 깊이로 정하고, 앞 덩어리 윤곽 안쪽은 뒤 덩어리 선을 지운다. 이것이 T자 교차다 (D-08, D-15).
- 3D 모델링은 엔진 밖이다. 모델링 도구가 생기면 같은 자세 형식(D-03)이나 실루엣 레퍼런스를 내보내고, 엔진은 읽기만 한다. 엔진에 메시·SDF·렌더 기능을 넣지 않는다.

### D-02 좌표계와 좌우
- 인물 기준 오른손 좌표계를 쓴다. `+y`는 위, `+z`는 인물이 바라보는 앞, `+x`는 **인물의 왼쪽**이다.
- 단위는 머리 길이(H)이고, 지면은 `y = 0`이다.
- `left`/`right`는 데이터, 라벨, 규칙 리포트 어디서나 인물 기준이다. 화면 기준 좌우는 카메라 모듈 안에서만 계산하고 밖으로 내보내지 않는다.

### D-03 자세 표현: 동세 곡선 + 의도 + 관절 덮어쓰기
- 관절 회전은 해부학 축 이름(`flex`, `abduct`, `twist`, 단위 도)으로 적고, 내부에서는 쿼터니언으로 바꾼다. 관절 가동 범위 규칙을 읽기 쉽게 하려는 선택이다.
- 풀이 순서:
  1. **동세 곡선**(3D 스플라인)을 먼저 둔다.
  2. 척추 관절을 곡선 위에 호 길이 비율로 배치한다. 곡선이 S자면 척추도 S자가 된다.
  3. 곡선이 이어지는 주 팔다리(예: 지지다리)는 곡선을 따라 배치한다.
  4. 나머지 팔다리는 목표점(손·발 위치)을 향한 두 마디 해석적 IK로 푼다.
  5. 마지막으로 `overrides`의 관절 값을 적용한다.
- 동세 곡선만 바꿔도 몸 전체가 따라 바뀐다. 검수 기준 5번이 이것을 확인한다.

자세 파일 예시:
```json
{
  "id": "P-005-lunge",
  "body": "male_7_5",
  "gesture": { "curve": [[0, 7.2, 0.3], [0, 4.5, 0], [0.2, 2.0, -0.8], [0.3, 0, -2.4]],
               "path": ["head", "spine", "leg.left"] },
  "intent": { "lead_leg": "left", "hands": { "right": { "target": [0.4, 4.0, 2.2] } } },
  "overrides": { "arm.left.elbow": { "flex": 40 } },
  "camera": { "view": "three_quarter_left", "pitch": -5 },
  "dynamic": false,
  "reference": { "source": "CMU mocap", "subject": "...", "trial": "...", "frame": 0, "license": "CMU (상업 사용 가능, 원본 재배포 금지)" }
}
```

### D-04 단계 분리와 캐시
- 각 단계는 순수 함수다. `출력 = 단계(이전 단계 출력, 이 단계 파라미터)`
- 단계마다 결과를 `out/<pose>/<stage>.json`으로 저장하고, 입력 해시를 함께 적는다. 해시가 같으면 다시 계산하지 않는다.
- 단계별로 따로 수정하려면 해당 단계 파라미터 파일만 바꾸면 된다. 이후 단계만 다시 계산된다.

### D-05 선 래스터라이저는 직접 만든다
- 시제품은 Pillow의 `line`을 짧은 마디마다 다른 굵기로 그려 마디 이음새가 보였다. 결과도 Pillow 버전에 따라 달라질 수 있다.
- 새 엔진은 numpy로 "폴리라인까지의 거리 → 덮임 비율" 방식의 안티에일리어싱 래스터라이저를 만든다. 꼭짓점마다 굵기와 진하기를 보간해 필압, 강세, 끝 가늘어짐을 이어진 선으로 표현한다. 계산은 선의 바운딩 박스 안에서만 한다.
- Pillow는 PNG 입출력과 라벨 글자에만 쓴다.

### D-06 결정성
- **난수는 선 ID에서 만든다.** 시드는 `hash(stroke_id, pass_index)`다. 시제품은 전역 난수 순서를 써서, 선 하나가 바뀌면 그 뒤의 모든 선 떨림이 바뀌었다. 이 구조로는 국소성을 지킬 수 없다.
- 시드 해시의 고정 접두값은 `drawsmith-seed`다(blake2b `person`). 바꾸면 모든 선의 난수와 기준 이미지가 바뀐다.
- 좌표는 래스터화 직전에 1/1024 픽셀 단위로 양자화해 부동소수점 끝자리 차이를 흡수한다.
- **고정 렌더 환경**은 다음과 같다.
  - 개발용 맥(macOS, arm64)
  - Python 3.14.6, numpy 2.4.6, Pillow 12.2.0 (`requirements.lock`)
  - 저장소에 포함한 폰트 `data/fonts/NotoSansKR-Regular.otf` (SIL OFL 1.1, 번들 허용)
- 다른 CPU 아키텍처에서도 픽셀까지 같은지는 보장하지 않는다. 스펙도 "고정 렌더 환경"을 기준으로 한다.

### D-07 국소성
- 그림은 세 레이어로 나눈다: **인물 잉크**, **라벨·리포트 글자**, **종이**.
- 국소성과 이미지 회귀는 인물 잉크 레이어로 판정한다. 규칙 통과 표시 같은 라벨이 바뀌어도 국소성 위반으로 치지 않는다.
- B안에서는 덩어리가 부위별 2D 도형이라, 한 부위를 바꾸면 그 부위 덩어리와 그 부위와 맞닿거나 겹치는 덩어리의 선만 다시 계산한다.
  - 겹침 판정: 덩어리 윤곽의 바운딩 박스가 겹치는 쌍만 본다.
  - 다시 그은 선은 지정 영역 안에 있어야 한다. 지정 영역은 스펙 정의(수정 전후 부위 윤곽의 바운딩 박스 합집합 + 최대 선 굵기)를 따른다.
  - 맞닿은 덩어리(예: 허리 도형)가 바뀌어 선이 지정 영역 밖으로 나가면 국소성 위반으로 리포트한다. 이 경우를 허용할지는 M1 테스트(t26)에서 실제 사례를 보고 정한다.
- 근거: SP-3 (2026-12-11). 부위별로 따로 계산한 경우 팔꿈치 각도 변경 후 지정 영역 밖 차이 0. 몸 전체를 하나로 합친 경우 영역 밖 깊이 값이 3만 픽셀 넘게 바뀜.

### D-08 윤곽 추출 (2026-12-11 변경)
- 광선 행진과 마칭 스퀘어를 쓰지 않는다. 윤곽은 2D 덩어리 도형에서 바로 나온다.
- 윤곽의 종류:
  - **외곽선**: 덩어리 윤곽 중 다른 덩어리에 가리지 않은 부분
  - **가림 윤곽**: 앞 덩어리의 윤곽 중 뒤 덩어리 위에 놓인 부분. 뒤 덩어리 선은 여기서 끊긴다(T자 교차)
  - **접힘선**: 관절의 접히는 쪽 겹침 윤곽. M3
- 가림 계산: 덩어리를 깊이 순서로 쌓고, 각 윤곽 폴리라인을 앞에 있는 덩어리의 2D 영역으로 잘라 보이는 부분만 남긴다. 계산은 폴리곤 클리핑(numpy)이다.
- 선 단계는 끊기는 끝을 살짝 가늘게 하고, 앞 덩어리 선은 이어서 긋는다.

### D-09 지면과 무게
- 발 덩어리에 접점 세 개(뒤꿈치, 엄지 뿌리, 새끼 뿌리)를 둔다. 앉는 자세는 엉덩이·손 접점을 쓴다.
- 지면에서 허용 오차 안에 있는 접점으로 지지 상태를 먼저 판정한다: `single`, `double`, `seated`, `airborne`
- 무게중심은 신체 분절 질량 비율표(Dempster 계열)로 계산한다. 시제품의 임의 가중치를 대신한다.
- 정적 자세는 무게중심이 지지 다각형(접점 볼록 껍질) 안에 있어야 한다. `dynamic: true` 자세(도약, 검 내려베기)는 정적 균형 검사 대신 동작 방향 검사를 한다. 동작 방향 규칙은 M4에서 정한다.

### D-10 규칙 엔진
- 규칙은 두 종류다.
  - **검사 규칙**: 단계 데이터를 읽고 통과 여부를 판정한다. 예: 팔 비례
  - **생성 규칙**: 그리는 방식을 정한다. 예: 가까운 팔다리가 몸통 선을 가림
- 생성 규칙도 반드시 짝이 되는 검사를 가진다. 시제품처럼 그리기 코드에 묻혀 검사되지 않는 규칙을 없애기 위해서다.
- 규칙 정의:
  ```python
  @rule(id="R-002", category="비례", stage="gesture", views="any",
        source="시트 03 지적", cross_check=["R-003", "R-004"])
  def arm_landmarks(g: GestureResult) -> Verdict: ...
  ```
- `Verdict`에는 통과 여부, 측정값, 기대값, 허용 오차, 근거 요소 ID(관절·덩어리·선)를 담는다.
- 시점에 따라 적용 여부가 다른 규칙은 `views`로 제한한다. 예: R-011 측면 머리 깊이, R-014 정면 무릎·발 간격
- 규칙 목록 문서 `docs/rules.md`는 레지스트리에서 자동 생성한다.

### D-11 선 출처 추적
- 선 ID 형식: `{단계}/{부위}/{종류}/{순번}`. 예: `line/arm.left.upper/outer/0`
- 선마다 다음을 기록한다: 원본 윤곽 ID, 덩어리 ID, 그 덩어리를 만든 관절과 자세 값 키, 적용된 생성 규칙 ID
- 조회 명령: `drawsmith trace <선 ID>`, `drawsmith trace --at x y` (그 픽셀을 지나는 선 찾기)

### D-12 기준 이미지
- 시제품 PNG가 장당 3.5MB인 이유는 종이 질감 노이즈가 압축을 막기 때문이다.
- 기준 이미지는 **인물 잉크 레이어만** 회색조+알파 PNG로 저장한다. 선 그림이라 압축이 잘 된다.
- 종이 질감은 시드 하나로 만드는 고정 텍스처라 결정성 테스트를 한 번만 한다.
- 위치: `tests/baselines/<pose>__<body>__<view>.png`와 메타데이터 `.json`(엔진 버전, 입력 해시, 승인 날짜)
- 갱신: `drawsmith regress --update`로 후보 이미지와 차이 이미지를 만들고, 검토자가 승인하면 `--approve`로 바꾼다.
- Git LFS는 쓰지 않는다. 용량이 문제가 되면 그때 다시 정한다.

### D-13 테스트 도구
- 표준 라이브러리 `unittest`를 쓴다. 이 맥에 pytest가 없고, 스펙상 추가 라이브러리는 승인이 필요하기 때문이다.
- pytest를 원하면 개발 전용 도구로 따로 승인받는다. 그리기 경로에는 들어가지 않는다.

### D-14 레퍼런스 입력
- CMU 모션캡처의 BVH 변환본을 읽는 파서를 직접 만든다. 텍스트 형식이라 numpy만으로 충분하다.
- 고른 프레임을 우리 관절 표현으로 바꾸고, 동세 곡선은 척추와 주 팔다리 관절에 맞춰 근사한다.
- 저장소에는 변환한 자세 값과 출처만 두고, 원본 BVH는 넣지 않는다(재배포 금지 조건).
- 나중에 3D 모델링 도구가 생기면 같은 자세 파일 형식을 내보내게 한다. 엔진은 입력 형식만 알고 모델링 도구는 모른다.

### D-15 지우개 (2026-12-11 추가)
- 그림은 "선 ID가 붙은 선 목록 + 지우개 획 목록"으로 남는다. 픽셀은 이 목록에서 매번 다시 만든다.
- **선 단위 지우기**: 선 ID, 부위, 단계로 선을 목록에서 뺀다.
  - 부위 수정(`drawsmith edit`)은 그 부위에서 나온 선을 지우고 다시 긋는 방식으로 동작한다. 다른 선은 목록에서 그대로라 픽셀도 그대로다(국소성).
  - 실수한 선 되돌리기도 같은 방식이다.
- **지우개 획**: 지우개 획은 폴리라인, 굵기, 세기(0~1)를 갖는다. 래스터라이저(D-05)로 지우개 덮임을 계산하고, 잉크 레이어에 `잉크 × (1 − 지우개 덮임 × 세기)`로 적용한다.
  - 지우개 획에도 ID가 붙는다: `erase/{부위}/{종류}/{순번}`. 종류 예: `trim`(넘친 끝), `cut`(겹침 끊기), `lift`(탐색 선 걷기)
  - 지우개 획은 선 단계가 생성 규칙으로 만들 수도 있고(T자 교차), 사용자가 명령으로 넣을 수도 있다.
  - 출처 추적(D-11)은 지우개 획과 그 획이 덮은 선을 함께 기록한다.
- **지운 자국**: 옵션. 켜면 지운 자리의 종이 질감을 조금 눌러(밝게) 자국을 남긴다. 기본은 끔.
- 명령: `drawsmith erase <pose> --stroke <선 ID> | --part <부위> | --path <획 파일>`
- 결정성: 지우개 획에 난수가 필요하면 선과 같은 방식으로 획 ID에서 만든다(D-06).

## Layer Structure
| 층 | 책임 | 의존 가능 |
|---|---|---|
| core | 벡터·쿼터니언, 스플라인, 해시, ID, 양자화 | 없음 |
| model | 정준 비례, 체형, 골격 계층, 자세 스키마, 관절 가동 범위 | core |
| geometry | 카메라 투영, 2D 도형(단면 윤곽, 폴리곤 클리핑) | core |
| ground | 접점, 지지 판정, 무게중심, 지지 다각형 | core, model |
| stages | 동세, 구조, 윤곽, 선 4단계 | core, model, geometry, ground |
| render | 선 래스터라이저, 지우개 적용, 종이, 레이어 합성, 시트 배치와 라벨 | core, stages 출력 데이터 |
| rules | 규칙 레지스트리, 22개 규칙, 리포트 | core, model, ground, stages 출력 데이터 |
| io | 자세·체형 파일, BVH 가져오기 | core, model |
| cli | 명령 진입점 | 모든 층 |

- 규칙(rules)은 render에 의존하지 않는다. 그림 픽셀이 아니라 단계 데이터로 판정한다.
- stages는 render를 모른다. 그리기 방식을 바꿔도 단계 데이터는 그대로다.

## Module Map
| Module | Path | Responsibility | Key Files |
|---|---|---|---|
| core | `drawsmith/core/` | 수학, 해시, ID, 양자화 | `vec.py`, `quat.py`, `spline.py`, `ids.py` |
| model | `drawsmith/model/` | 체형, 골격, 자세 스키마 | `skeleton.py`, `body.py`, `pose.py`, `limits.py` |
| geometry | `drawsmith/geometry/` | 카메라 투영, 2D 도형 | `camera.py`, `shape2d.py`, `clip.py` |
| ground | `drawsmith/ground/` | 지지 판정, 무게중심 | `contacts.py`, `com.py` |
| stages | `drawsmith/stages/` | 4단계 | `gesture.py`, `structure.py`, `contour.py`, `line.py` |
| render | `drawsmith/render/` | 래스터화, 지우개, 합성, 시트 | `raster.py`, `eraser.py`, `paper.py`, `layers.py`, `sheet.py` |
| rules | `drawsmith/rules/` | 규칙과 리포트 | `registry.py`, `proportion.py`, `weight.py`, `anatomy.py`, `front.py`, `overlap.py`, `report.py` |
| io | `drawsmith/io/` | 파일 입출력, BVH | `files.py`, `bvh.py` |
| provenance | `drawsmith/provenance.py` | 선 출처 기록과 조회 | — |
| cli | `drawsmith/cli.py` | 명령 | — |
| data | `data/` | 자세, 체형, 폰트 | `poses/*.json`, `bodies/*.json`, `fonts/` |
| tests | `tests/` | 단위, 규칙, 결정성, 국소성, 회귀 | `baselines/` |
| docs | `docs/` | 스펙, 강평 기록, 규칙 목록 | `Specs-Drawsmith.md`, `critiques/` |
| archive | `archive/croquis-prototype/` | 시제품과 시트 01·05·08·09 | 수정하지 않음 |
| spikes | `spikes/` | 설계 검증용 실험 코드 | `sp3_locality.py`, `sp6_contrapposto_look.py` |

## 명령 (CLI)
| 명령 | 용도 |
|---|---|
| `drawsmith render <pose> [--body] [--view] [-o]` | 4단계 실행 후 그림과 규칙 리포트 출력 |
| `drawsmith edit <pose> --set arm.left.elbow.flex=40` | 부위 지정 수정, 새 자세 파일 저장 |
| `drawsmith check <pose>` | 규칙 검사만 실행 |
| `drawsmith trace <선 ID> \| --at x y` | 선 출처 조회 |
| `drawsmith diff <a.png> <b.png>` | 차이 이미지, 바운딩 박스, 픽셀 수 |
| `drawsmith regress [--update] [--approve]` | 이미지 회귀 검사와 기준 갱신 |
| `drawsmith erase <pose> --stroke <선 ID> \| --part <부위> \| --path <획 파일>` | 선 지우기, 지우개 획 넣기 (D-15) |
| `drawsmith import-bvh <file> --frame N` | 레퍼런스 자세 가져오기 |
| `drawsmith rules --md` | 규칙 목록 문서 생성 |

## Dependency Graph
```mermaid
graph TD
  pose[자세 파일] --> G[stages.gesture]
  body[체형 파일] --> G
  G -->|gesture.json: 곡선, 3D 관절, 지지 상태| S[stages.structure]
  cam[geometry.camera] --> S
  S -->|structure.json: 투영 관절, 2D 덩어리, 깊이 순서, 접점| C[stages.contour]
  C -->|contour.json: 보이는 윤곽, 가림 관계| L[stages.line]
  L -->|line.json: 선, 굵기, 출처| R[render]
  E[지우개 획 목록] --> R
  R --> png[인물 잉크 / 라벨 / 종이 → PNG]
  G --> RU[rules]
  S --> RU
  C --> RU
  L --> RU
  RU --> rep[report.json + 시트 라벨]
```

## File Role Index
파일을 추가하는 구현 담당이 채운다.

| File | Path | Role | Dependencies |
|---|---|---|---|
| sdf_raymarch_bench.py | `spikes/` | SDF 광선 행진 속도 측정 (이전 D-01 A안 근거, B안 채택 후 기록용) | numpy, Pillow |
| requirements.lock | `/` | 고정 렌더 환경 버전 (D-06) | — |
| env.py | `drawsmith/` | 실행 환경이 requirements.lock과 같은지 검사 (`python3 -m drawsmith.env`) | numpy, Pillow (없어도 동작) |
| cli.py | `drawsmith/` | 명령 진입점 (`python3 -m drawsmith`). 명령 8개의 인자만 정의, 실행은 미구현(종료 코드 3) | argparse |
| __main__.py | `drawsmith/` | `python3 -m drawsmith` 실행용 | cli |
| `__init__.py` | `drawsmith/{core,model,geometry,ground,stages,render,rules,io}/` | 층별 패키지. 책임과 의존 가능 층을 docstring에 적음 | — |
| provenance.py | `drawsmith/` | 선 출처 기록과 조회 자리 (D-11, 미구현) | — |
| ids.py | `drawsmith/core/` | 선 ID 만들기·검사, 선 ID와 패스 번호로 시드와 난수 생성기 만들기 (blake2b → PCG64) | numpy |
| quant.py | `drawsmith/core/` | 좌표를 1/1024 픽셀 단위로 양자화 | numpy |
| vec.py | `drawsmith/core/` | 3D 벡터 도구 (단위 벡터, 내적·외적, 수직 성분, 각도). 길이 0·NaN은 오류 | numpy |
| quat.py | `drawsmith/core/` | 쿼터니언 (w, x, y, z)과 해부학 축 회전 `from_anatomical(flex, abduct, twist)`. 로컬 +y가 뼈 방향, flex=x축, abduct=z축, twist=y축, 합성 R_flex·R_abduct·R_twist | numpy, core.vec |
| spline.py | `drawsmith/core/` | 동세 곡선 `Spline3`. 구심 Catmull-Rom(제어점을 지나고 고리 없음), 호 길이 비율로 위치·접선 조회 | numpy, core.vec |
| camera.py | `drawsmith/geometry/` | 직교 카메라 투영 `Camera(yaw, pitch, target)` (D-02). 시점 이름 7개 → 기본 각도, 화면 좌표(u 오른쪽, v 위)와 깊이, 단축 비율, 픽셀 좌표(y 아래). 화면 좌우는 이 파일 안에서만 계산 | numpy, core.vec |
| sp6_contrapposto_look.py | `spikes/` | 콘트라포스토 1장 생김새 확인 (SP-6) | numpy, Pillow |
| sp7_2d_masses.py | `spikes/` | 콘트라포스토 1장을 투영 관절 + 2D 덩어리 + 폴리곤 가림으로 그림 (SP-7). 기록용 | numpy, Pillow, sp6_contrapposto_look |
| sp5_raster_bench.py | `spikes/` | 선 래스터라이저 loop/batch 속도 비교 (SP-5, D-05 근거) | numpy, Pillow, core.ids, core.quant |
| raster.py | `drawsmith/render/` | 선 래스터라이저 (D-05). 거리 → 덮임 비율, 꼭짓점별 굵기·진하기 보간, 선 안은 최댓값·선끼리는 투과율 곱. `InkCanvas`, `rasterize`, `stroke_coverage` | numpy, core.quant |
| raster_specimen.py | `spikes/` | 래스터라이저 선 견본 시트와 시제품 방식 비교 그림 (t05 확인용). 필압 줄은 선 ID 난수로 만든 임시 불규칙 필압 | numpy, Pillow, core.ids, render.raster |
| fixture.py | `drawsmith/render/` | 고정 선 묶음 (M0 결정성·회귀 검사 대상). 무작위 값은 선 ID 난수에서만 나옴 | numpy, core.ids, render.raster |
| regress.py | `drawsmith/` | 이미지 회귀 검사와 기준 갱신 (D-12). `drawsmith regress [--update] [--approve]` 본체 | numpy, Pillow, env, render.fixture |
| test_regress.py | `tests/` | 기준 이미지 저장·비교·승인 흐름 검사와 실제 회귀 검사 (t07) | unittest, numpy, Pillow, regress |
| sp3_locality.py | `spikes/` | 국소성 스파이크 (SP-3). 팔꿈치 각도 변경 시 몸 전체 SDF·이분법 보정·부위별 광선 행진의 영역 밖 차이 비교. B안 근거, 기록용 | numpy, Pillow |
| test_core_math.py | `tests/` | core 수학 검사 (t13). 회전이 로드리게스 공식과 같음, 해부학 축 방향, twist가 뼈 방향 유지, 곡선이 제어점 통과·호 길이 등간격·고리 없음, 잘못된 입력 오류 | unittest, numpy, core.vec, core.quat, core.spline |
| test_camera.py | `tests/` | 카메라 투영 검사 (t17). 정면에서 인물 왼쪽이 화면 오른쪽, 향한 쪽이 가까움, 시점별 단축 비율, 축 직교·오른손 좌표, SP-6 카메라와 같음, 잘못된 입력 오류 | unittest, numpy, geometry.camera |
| test_determinism.py | `tests/` | 결정성 검사 (AC-1, t06). 2회 렌더 비트 동일, PYTHONHASHSEED 다른 별도 프로세스 동일, 선 ID 시드 고정값과 선별 난수 독립 | unittest, numpy, core.ids, render.raster |

## 위험과 먼저 할 검증 (Spikes)
| ID | 위험 | 검증 방법 | 시점 |
|---|---|---|---|
| SP-1 | 광선 행진 속도 | B안 채택으로 필요 없음 (2026-12-11). 대신 2D 덩어리 + 선 렌더 시간은 M1 render에서 기록 | 취소 |
| SP-2 | 윤곽 벡터화 품질 | B안 채택으로 필요 없음 (2026-12-11). 윤곽이 2D 도형에서 바로 나옴 | 취소 |
| SP-3 | 국소성 | 팔꿈치 각도만 바꾸고 지정 영역 밖 차이 확인 (완료, 2026-12-11). 부위별 계산은 0, 몸 전체 합성은 깊이 값 3만 픽셀 넘게 바뀜. B안의 부위별 2D 덩어리 결정 근거. 기록: `docs/spikes/2026-12-11_sp3_locality.md` | 완료 |
| SP-4 | 동세 곡선 풀이 | 같은 관절 길이로 곡선이 바뀔 때 척추가 꺾이지 않고 따라오는지 | M1 |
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
