// 무늬 그림: 근육 경계선과 결을 살빛에 곱해 입힘 (굴곡만으로는 메시 간격보다 가는 선이 안 나옴).
// 그림 두 장(앞·뒤)은 몸을 기준 자세로 세워 앞에서 본 자리에 맞춘 것이고, 정점마다 그 자리(A: 0~1)와 앞(+)·뒤(-)를 바라보는 몫(W)을 받음.
// 옆을 바라보는 면처럼 몫이 0인 자리는 그림의 평균 밝기(a)만 곱함 (무늬가 든 자리만 어두워져 몸 둘레가 밝은 띠로 뜨지 않게).
// 셋째 그림(S)이 있으면 앞·뒤 그림이 닿지 않는 면에 입힘: 정점마다 그 그림에서의 자리(A2: 0~1)와 몫(W2: 0~1)을 따로 받아, 앞·뒤 그림으로 낸 값 위에 몫만큼 섞음.
// 무게는 모양 지도와 같은 식으로 근육량·체지방을 따름 (살이 두꺼우면 사라짐).
function musTexInit(geo, mat, redraw) {
  const T = MUS && MUS.tex; if (!T) return; const n = MESH.count, nt = MESH.total, P = MUS.fine ? MUS.fine.P : null;
  // 원래 정점의 값을 잘게 나눈 새 정점까지 모서리 가운데 값으로 늘림 (c: 정점마다 값의 개수)
  const grow = (src, c) => { const o = new Float32Array(c * nt); o.set(src.subarray(0, c * n));
    for (let j = 0; P && j < nt - n; j++) { const a = P[2*j], b = P[2*j+1], k = n + j; for (let i = 0; i < c; i++) o[c*k+i] = 0.5 * (o[c*a+i] + o[c*b+i]); }
    return o; };
  geo.setAttribute('musTexA', new THREE.BufferAttribute(grow(T.A, 2), 2)); geo.setAttribute('musTexW', new THREE.BufferAttribute(grow(T.W, 1), 1));
  const side = !!(T.S && T.A2 && T.W2);
  if (side) { geo.setAttribute('musTexA2', new THREE.BufferAttribute(grow(T.A2, 2), 2)); geo.setAttribute('musTexW2', new THREE.BufferAttribute(grow(T.W2, 1), 1)); }
  const ld = u => { const t = new THREE.TextureLoader().load(u, redraw); t.colorSpace = THREE.NoColorSpace; t.anisotropy = 4; return t; };
  T.u = {musTexF: {value: ld(T.F)}, musTexB: {value: ld(T.B)}, musTexK: {value: 0}, musTexG: {value: T.g}, musTexM: {value: T.a}};
  if (side) T.u.musTexS = {value: ld(T.S)};
  mat.onBeforeCompile = sh => { Object.assign(sh.uniforms, T.u);
    sh.vertexShader = sh.vertexShader.replace('#include <common>', '#include <common>\nattribute vec2 musTexA; attribute float musTexW; varying vec2 vMusTexA; varying float vMusTexW;' + (side ? ' attribute vec2 musTexA2; attribute float musTexW2; varying vec2 vMusTexA2; varying float vMusTexW2;' : ''))
      .replace('#include <begin_vertex>', '#include <begin_vertex>\nvMusTexA = musTexA; vMusTexW = musTexW;' + (side ? ' vMusTexA2 = musTexA2; vMusTexW2 = musTexW2;' : ''));
    sh.fragmentShader = sh.fragmentShader.replace('#include <common>', '#include <common>\nuniform sampler2D musTexF; uniform sampler2D musTexB; uniform float musTexK; uniform float musTexG; uniform float musTexM; varying vec2 vMusTexA; varying float vMusTexW;' + (side ? ' uniform sampler2D musTexS; varying vec2 vMusTexA2; varying float vMusTexW2;' : ''))
      .replace('#include <color_fragment>', '#include <color_fragment>\n{ float t = vMusTexW > 0.0 ? texture2D(musTexF, vMusTexA).r : texture2D(musTexB, vMusTexA).r; float v = mix(musTexM, pow(t * 1.275, musTexG), min(1.0, abs(vMusTexW)));'
        + (side ? ' v = mix(v, pow(texture2D(musTexS, vMusTexA2).r * 1.275, musTexG), clamp(vMusTexW2, 0.0, 1.0));' : '') + ' diffuseColor.rgb *= mix(1.0, v, musTexK); }'); };
  mat.needsUpdate = true;
}
