# 자세 편집기

브라우저에서 자세를 잡는 단일 HTML 편집기. 결과는 `drawsmith.pose/1` 자세 파일이다.
몸 메시는 `drawsmith body`(D-24)와 같은 계산(뼈 맞춤 + 선형 스키닝)을 브라우저에서 한다.

## 만들기

```bash
python tools/poseeditor/build.py --body <골격 체형> [--style <화풍>] \
  --mesh-body spikes/mh/body_example.json \
  --preset "이름=자세.json" ... -o out/poseeditor
```

`out/poseeditor/index.html`과 `mesh.json`이 생긴다. 둘을 같은 곳에 두고 연다 (`?mesh=다른.json`으로 메시 바꾸기).
체형·자세 값은 입력 파일에서만 온다. 이 폴더에는 값을 두지 않는다.

## 조작

- 손·발·무릎·팔꿈치 공을 끌어 옮긴다. 팔이 모자라면 곧게 펴지고, 뻗기 도움이 켜져 있으면 쇄골 → 가슴 → 허리가 따라온다.
- 몸을 누르면 그 관절에 고리 3개(굽힘·비틀림·벌림)가 뜬다. 고른 관절의 각도와 관절 범위 막대가 보인다.
- 손·발 잠금, 대칭 복사, 균형 맞추기(무게중심을 받침 안으로), 관절 범위 맞추기, 되돌리기.
- 빈 곳을 짧게 누르면 공이 숨고, 관절 근처로 가면 다시 보인다.
- 저장: Claude 아티팩트로 열면 아티팩트 저장소(`poses`)에, 아니면 「파일 복사」로 자세 파일을 복사한다.

## 파일

| 파일 | 내용 |
|---|---|
| `build.py` | 골격·관절 범위·미리 넣을 자세(IK 형식으로 바꿈)와 몸 메시 자료를 만들고 쪽을 조립 |
| `page.html` | 화면 틀 (three.js 0.170, CDN) |
| `solver.js` | 골격 풀기 (drawsmith skeleton과 같은 계산) |
| `checks.js` | 무게중심·받침·관절 범위 검사 |
| `app.js` | 화면, 끌기·고리, 스키닝, 저장 |
