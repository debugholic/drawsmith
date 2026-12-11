# Drawsmith

A headless, deterministic figure-drawing engine meant to be driven by AI agents through commands and data files. No generative models: the same pose file always produces the same pixels in the pinned render environment.

> Status: early development. M0 (deterministic line rasterizer, image regression) is done. M1 (gesture, 2D masses, contours, lines, eraser) is in progress. Most commands are not implemented yet and exit with code 3.

## 소개

Drawsmith는 AI가 명령과 데이터 파일로 조작하는 헤드리스 인체 드로잉 엔진입니다. 생성형 AI를 쓰지 않고, 같은 입력이면 고정 렌더 환경에서 픽셀 단위로 같은 그림을 냅니다.

- 자세는 3D 관절과 시점으로 정의하고, 덩어리·윤곽·선은 투영된 관절을 기준으로 2D에서 그립니다.
- 동세 → 구조 → 윤곽 → 선 4단계를 각각 데이터로 남깁니다.
- 모든 선에는 ID가 있고, 어떤 자세 값과 규칙에서 나왔는지 조회할 수 있게 합니다.
- 강평을 규칙으로 바꾸고, 이미지 회귀 검사로 지킵니다.

## 실행

```
pip install -r requirements.lock
python3 -m drawsmith.env        # 렌더 환경 확인
python3 -m drawsmith --help
python3 -m drawsmith regress    # 기준 이미지 회귀 검사
python3 -m unittest
```

결정성은 `requirements.lock`에 적힌 환경(Python 3.14.6, numpy 2.4.6, Pillow 12.2.0, macOS arm64)에서만 보장합니다. 다른 환경에서는 픽셀이 조금 다를 수 있습니다.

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
