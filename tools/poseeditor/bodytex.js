// 무늬 그림: 근육 경계선과 결을 살빛에 곱해 입힘 (굴곡만으로는 메시 간격보다 가는 선이 안 나옴).
// 그림 두 장(앞·뒤)은 몸을 기준 자세로 세워 앞에서 본 자리에 맞춘 것이고, 정점마다 그 자리(A: 0~1)와 앞(+)·뒤(-)를 바라보는 몫(W)을 받음.
// 옆을 바라보는 면처럼 몫이 0인 자리는 그림의 평균 밝기(a)만 곱함 (무늬가 든 자리만 어두워져 몸 둘레가 밝은 띠로 뜨지 않게).
// 셋째 그림(S)이 있으면 앞·뒤 그림이 닿지 않는 면에 입힘: 정점마다 그 그림에서의 자리(A2: 0~1)와 몫(W2: 0~1)을 따로 받아, 앞·뒤 그림으로 낸 값 위에 몫만큼 섞음.
// 무게는 모양 지도와 같은 식으로 근육량·체지방을 따름 (살이 두꺼우면 사라짐).
function musTexInit(geo, mat, redraw) {
  const T = MUS && MUS.tex; if (!T) return; const n = MESH.count, nt = MESH.total, P = MUS.fine ? MUS.fine.P : null;
  // 원래 정점의 값을 잘게 나눈 새 정점까지 모서리 가운데 값으로 늘림 (c: 정점마다 값의 개수)
  const grow = (src, c) => { const o = new Float32Array(c * MESH.all); o.set(src.subarray(0, c * n));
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

// 발톱과 발가락 마디의 주름 (다른 몸과 다시 지은 발이 함께 씀). 격자(1mm)보다 가늘어 화소마다 셈함.
// nailAt: 발톱 가장자리까지의 거리(cm), 안쪽이 +. foldAt: (발톱 뿌리에서 뒤로, 옆 -1~1, 세기)
// 발가락 마디의 살 주름: 격자(1mm)보다 가늘어 높이로 셈해 면의 방향만 기울임. vFold = (발톱 뿌리에서 뒤로, 옆 -1~1, 세기), 돌려주는 높이는 cm
const FOLD = `
varying vec3 vFold;
float foldLine(float d, float at, float deep, float px) { float w = max(.026, px); return -deep * .026 / w * exp(-(d - at) * (d - at) / (w * w)); }
float foldHigh() {
  float p = vFold.y, d = vFold.x - .07 * p * p, px = fwidth(vFold.x) * .8, j = .016 * sin(5. * p + 1.) , k = .02 * sin(4. * p + 3.), l = smoothstep(.5, -.3, p), r = smoothstep(-.5, .3, p);   // l, r: 옆까지 이어지지 않는 골
  float h = foldLine(d, .58 - j, .6 * r, px) + foldLine(d, 1.16 + k, .6 * l, px) + foldLine(d, 1.30 - j, 1., px) + foldLine(d, 1.45 - k, .7 * r, px) + foldLine(d, 1.60 + j, .5 * l, px);
  return h * .011 * vFold.z;
}`;
const NAIL_COLOR = '{ float n = max(fwidth(vNail), .01); diffuseColor.rgb *= mix(vec3(1.), vec3(1.16, 1.09, 1.09), smoothstep(-n, n, vNail)) * (1. - .22 * exp(-vNail * vNail * 500.)) * (1. + 9. * foldHigh()); }';
const NAIL_NORMAL = `{ float g = max(.03, fwidth(vNail)), h = (foldHigh() - .012 * .03 / g * exp(-vNail * vNail / (g * g))) / 25.7; vec3 q = -vViewPosition, X = dFdx(q), Y = dFdy(q), a = cross(Y, normal), b = cross(normal, X); float D = dot(X, a) * faceDirection;
  if (abs(vFold.z) + step(-.2, vNail) > 0.) normal = normalize(abs(D) * normal - sign(D) * (dFdx(h) * a + dFdy(h) * b)); }`;
function footSkinInit(geo, mat) {   // 다시 지은 발(feet.js)의 발톱과 주름을 근육 무늬 위에 덧붙임
  const F = MESH.feet; if (!F) return; const N_ = new Float32Array(MESH.all).fill(-1), Z = new Float32Array(3 * MESH.all); N_.set(F.nail, MESH.total); Z.set(F.fold, 3 * MESH.total);
  geo.setAttribute('nailAt', new THREE.BufferAttribute(N_, 1)); geo.setAttribute('foldAt', new THREE.BufferAttribute(Z, 3)); const before = mat.onBeforeCompile;
  mat.onBeforeCompile = (sh, r) => { before(sh, r);
    sh.vertexShader = sh.vertexShader.replace('#include <common>', '#include <common>\nattribute float nailAt; attribute vec3 foldAt; varying vec3 vFold; varying float vNail;').replace('#include <begin_vertex>', '#include <begin_vertex>\nvNail = nailAt; vFold = foldAt;');
    sh.fragmentShader = sh.fragmentShader.replace('#include <common>', '#include <common>\nvarying float vNail;\n' + FOLD).replace('#include <color_fragment>', '#include <color_fragment>\n' + NAIL_COLOR).replace('#include <normal_fragment_maps>', '#include <normal_fragment_maps>\n' + NAIL_NORMAL); };
  mat.needsUpdate = true;
}
