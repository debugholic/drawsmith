# Drawsmith

A headless, deterministic drawing tool meant to be driven by AI agents through commands and data files. It provides the tools (projection, skeleton math, 2D shapes and clipping, brush strokes, eraser, layers, measurement, rule-file evaluation); what to draw and in what order is up to the caller. No generative models: the same drawing file always produces the same pixels in the pinned render environment.

> Status: early development. M0 (deterministic line rasterizer, image regression) is done. M1 is in progress: the drawing file commands (`new`, `stroke`, `landmark`, `apply`) work. Other commands are not implemented yet and exit with code 3.

## 소개

Drawsmith는 AI가 명령과 데이터 파일로 쓰는 헤드리스 그림 도구입니다. 화가가 쓰는 그림 앱처럼 도구 기능만 갖고, 무엇을 어떤 순서로 그릴지는 쓰는 쪽이 정합니다. 생성형 AI를 쓰지 않고, 같은 그림 파일이면 고정 렌더 환경에서 픽셀 단위로 같은 그림을 냅니다.

- 골격 계산과 카메라 투영으로 관절의 화면 좌표, 깊이, 단축 비율을 구합니다.
- 2D 윤곽 도형, 폴리곤 클리핑, 브러시 선, 지우개, 레이어, 종이를 제공합니다.
- 그림은 선, 지우개 획, 기준점, 레이어로 된 그림 파일(JSON) 하나로 남습니다.
- 모든 선에는 ID가 있고, 넣을 때 붙인 출처를 조회할 수 있게 합니다.
- 측정과 규칙 파일 평가, 이미지 회귀 검사를 제공합니다. 체형, 자세, 규칙 값은 도구에 넣지 않습니다.

## 실행

```
pip install -r requirements.lock
python3 -m drawsmith.env        # 렌더 환경 확인
python3 -m drawsmith --help
python3 -m drawsmith regress    # 기준 이미지 회귀 검사
python3 -m drawsmith mass body.json pose.json masses.json --fit 1200 1650 -o masses.out.json   # 덩어리 바깥선
python3 -m drawsmith figure pack/ pose.json --muscle 2.2 --fat 0.85 --yaw 28 -o body.json   # 자세 → 입체 몸 (node 필요)
python3 -m drawsmith sketch body.json line.json --add drawing.json --paper   # 입체 몸 → 그림 선
python3 -m drawsmith curve plan.json --add drawing.json   # 선 계획 → 선, 굽음 측정
python3 -m drawsmith regress drawings/ --baselines baselines/   # 그림 폴더 회귀 검사
python3 -m unittest
```

결정성은 `requirements.lock`에 적힌 환경(Python 3.14.6, numpy 2.4.6, Pillow 12.2.0, macOS arm64 또는 x86_64)에서만 보장합니다. 다른 환경에서는 픽셀이 조금 다를 수 있습니다.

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
