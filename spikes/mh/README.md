# MakeHuman 몸 메시 시험 (spike)

drawsmith `body`(D-24)가 쓰는 몸 메시 자산과, 아직 명령이 아닌 시험 스크립트를 둔다.

| 파일 | 내용 |
|---|---|
| `assets/` | MakeHuman 1.1 기본 메시·뼈대·무게·변형 목표 일부. 모두 CC0 (`assets/LICENSE.ASSETS.md`), 받은 곳은 `assets/SOURCES.md` |
| `body_example.json` | 예시 몸 파일 (`drawsmith.bodymesh/1`). 변형 목표 무게는 예시 값. 실제 체형 값은 아트 담당 폴더에 둔다 |
| `paint_spike.py` | 채색 시험: 납작한 밑색 + 그림자 한 단계 + 가는 선, 옷 칸 나누기, 중절모, 구두. 나중에 `paint` 명령으로 옮길 기준 구현 |
| `paint_example.json` | `paint_spike.py` 설정 예시 (`sk`, `posed` 경로는 직접 만든 출력으로 바꾼다) |
| `measure_body.py` | 몸 메시 점검: 무릎 치우침, 어깨 윗선 기울기, 가슴 돌출 |

## 돌려 보기

```bash
python -m drawsmith skeleton <골격 체형> <자세> --scale 100 --origin 0 0 -o out/sk.json
python -m drawsmith body <골격 체형> <자세> spikes/mh/body_example.json --scale 100 --origin 0 0 -o out/mesh.json
python spikes/mh/paint_spike.py "$(cat spikes/mh/paint_example.json)" out/paint.png
python spikes/mh/measure_body.py <골격 체형> <서 있는 자세> spikes/mh/body_example.json
```

몸 파일 안 경로(메시·뼈대·변형 목표)는 몸 파일이 있는 폴더 기준이다.
