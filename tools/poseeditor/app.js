// ---------- 3D ----------
const $ = id => document.getElementById(id);
const cvs = $('cv'), stage = $('stage');
const renderer = new THREE.WebGLRenderer({canvas: cvs, antialias: true, alpha: true});
renderer.setPixelRatio(Math.min(devicePixelRatio || 1, 2));
renderer.setScissorTest(false);
const scene = new THREE.Scene();
// 빛 세기: 밝은 면이 하얗게 날아가지 않는 만큼만. 세면 몸이 통째로 희게 떠서 근육 사이 그늘과 살 위 무늬가 묻힘
scene.add(new THREE.HemisphereLight(0xffffff, 0x8a8178, 1.1));
const sun = new THREE.DirectionalLight(0xffffff, 1.2); sun.position.set(4, 10, 7); scene.add(sun);
const rim = new THREE.DirectionalLight(0xffffff, 0.45); rim.position.set(-6, 4, -6); scene.add(rim);
// 빛은 카메라를 따라 돎: 뒤나 옆에서 봐도 등·종아리 굴곡이 앞에서 본 가슴처럼 그늘로 드러나게
const SUN = new THREE.Vector3(4, 10, 7), RIM = new THREE.Vector3(-6, 4, -6), _lv = new THREE.Vector3();
function lightFollow(t) { for (const [l, v] of [[sun, SUN], [rim, RIM]]) { l.position.copy(t).add(_lv.copy(v).applyQuaternion(cam.quaternion)); l.target.position.copy(t); l.target.updateMatrixWorld(); } }
const CT = new THREE.Vector3(0, 3.6, 0);
const cam = new THREE.PerspectiveCamera(32, 1, 0.1, 300);
const setYaw = (yaw, pitch = 8, dist) => { const y = yaw / R2D, p = pitch / R2D, d = dist || cam.position.distanceTo(orbit ? orbit.target : CT) || 18;
  const t = orbit ? orbit.target : CT; cam.position.set(t.x + d * Math.sin(y) * Math.cos(p), t.y + d * Math.sin(p), t.z + d * Math.cos(y) * Math.cos(p)); cam.lookAt(t); orbit && orbit.update(); };
const ortho = yaw => { const c = new THREE.OrthographicCamera(-1, 1, 1, -1, 0.1, 100), y = yaw / R2D; c.position.set(30 * Math.sin(y), CT.y, 30 * Math.cos(y)); c.lookAt(CT.x, CT.y, CT.z); return c; };
const insets = [{cam: ortho(90), el: $('in0')}, {cam: ortho(0), el: $('in1')}];
// 손잡이·도움 그림은 먼저: 끌기를 컨트롤보다 먼저 받는다
let orbit = null;
const gizmo = new TransformControls(cam, cvs);
gizmo.setMode('rotate'); gizmo.setSpace('local'); gizmo.setSize(1.25);
const proxy = new THREE.Object3D(); scene.add(proxy);
scene.add(gizmo.getHelper());
orbit = new OrbitControls(cam, cvs); orbit.target.copy(CT); orbit.enableDamping = false;
orbit.mouseButtons = {LEFT: THREE.MOUSE.ROTATE, MIDDLE: THREE.MOUSE.DOLLY, RIGHT: THREE.MOUSE.PAN};
orbit.touches = {ONE: THREE.TOUCH.ROTATE, TWO: THREE.TOUCH.DOLLY_PAN};
setYaw(45, 8, 19);
gizmo.addEventListener('dragging-changed', e => { orbit.enabled = !e.value; });
// 바닥·무게
const ground = new THREE.GridHelper(12, 24, 0x9a9188, 0xc9c2b9); ground.material.transparent = true; ground.material.opacity = .45; scene.add(ground);
const hullGeo = new THREE.BufferGeometry(), hullMat = new THREE.MeshBasicMaterial({color: 0x2f8a57, transparent: true, opacity: .35, side: THREE.DoubleSide, depthWrite: false});
const hull = new THREE.Mesh(hullGeo, hullMat); scene.add(hull);
const comBall = new THREE.Mesh(new THREE.SphereGeometry(0.12, 16, 12), new THREE.MeshBasicMaterial({color: 0x2f8a57, depthTest: false}));
comBall.renderOrder = 5; scene.add(comBall);
const plumbGeo = new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(), new THREE.Vector3()]);
const plumb = new THREE.Line(plumbGeo, new THREE.LineDashedMaterial({color: 0x2f8a57, dashSize: .18, gapSize: .12, depthTest: false}));
plumb.renderOrder = 5; scene.add(plumb);
// 손·발 공 끈: 끄는 중(또는 잠겨서 못 닿을 때) 공과 실제 손·발 사이 점선
const tetherGeo = new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(), new THREE.Vector3()]);
const tether = new THREE.Line(tetherGeo, new THREE.LineDashedMaterial({color: 0xc8371e, dashSize: .06, gapSize: .05, depthTest: false}));
tether.renderOrder = 6; tether.visible = false; scene.add(tether);
let tetherNm = null;   // 지금 끄는 손·발 공 (ik 이름)
// 뼈대
const boneGeo = new THREE.BufferGeometry(); boneGeo.setAttribute('position', new THREE.BufferAttribute(new Float32Array((N.length - 1) * 6), 3));
const bones = new THREE.LineSegments(boneGeo, new THREE.LineBasicMaterial({color: 0x3d63b8, depthTest: false}));
bones.renderOrder = 4; bones.visible = false; scene.add(bones);
// 손잡이
const HCOL = {target: 0xc8371e, pole: 0xe39a2b, pelvis: 0x3d63b8, acro: 0x2f9e6e, tip: 0x7a5aa6, spine: 0x5b8fd6, nape: 0x1f9a8a};
const handles = [];
const mkH = (kind, nm) => { const m = new THREE.Mesh(new THREE.SphereGeometry(1, 20, 14), new THREE.MeshBasicMaterial({color: HCOL[kind], depthTest: false, transparent: true, opacity: .92}));
  m.renderOrder = 6; scene.add(m); handles.push({kind, nm, m}); };
for (const nm of Object.keys(CH)) { mkH('target', nm); mkH('pole', nm); }
mkH('pelvis', 'pelvis');
for (const side of ['left', 'right']) if (IDX['clavicle.' + side] !== undefined) mkH('acro', side);   // 견봉: 견갑 내밈·모음·올림
for (const side of ['left', 'right']) for (const f of ['thumb', 'index', 'middle', 'ring', 'little']) mkH('tip', side + '.' + f);
for (const nm of ['waist', 'chest', 'neck']) if (IDX[nm] !== undefined) mkH('spine', nm);
if (IDX['head'] !== undefined && IDX['neck'] !== undefined) mkH('nape', 'head');   // 목 공 (머리 밑): 끌면 머리를 앞뒤·위아래로 (아래 목 숙임 + 위 목 젖힘, 머리 방향은 그대로)   // 척추 공: 누르면 그 관절을 고름 (고리·칸으로 돌림)   // 손가락 끝 (손목을 골랐을 때만 보임)
// ---------- 몸 메시 (bodymesh.pose와 같은 계산) ----------
let MESH = null, geo = null, body = null;
const b64 = (s, T) => { const bin = atob(s), u = new Uint8Array(bin.length); for (let i = 0; i < bin.length; i++) u[i] = bin.charCodeAt(i); return new T(u.buffer); };
function rotBetweenPy(a, b) {
  a = unit(a); b = unit(b); const v = cross(a, b), c = dot(a, b), s = norm(v);
  if (s < 1e-12) { if (c > 0) return I3(); return axisAngle(cross(a, Math.abs(a[0]) < 0.9 ? [1,0,0] : [0,1,0]), 180); }
  return axisAngle(v, Math.atan2(s, c) * R2D);
}
// 발가락 저절로: 값을 정하지 않은 쪽은, 발끝이 바닥에 닿는 만큼 발가락을 젖혀 바닥에 붙임. 발볼이 조금 떠 있어도 발끝이 닿으면 꺾이고, 발끝이 바닥에서 떨어지면 폄
const AUTO = {}, TOE_BACK = 70, TOE_PAD = 0.09;   // TOE_BACK: 발가락 뿌리 관절이 젖혀지는 한도 (도). TOE_PAD: 뒤꿈치를 들면 발볼 관절은 살 두께만큼 떠도 살은 바닥에 닿아 있음
const TOE0 = {};   // 쉬는 발: 발끝(t)과 발볼(b)이 바닥에서 뜬 높이, 발가락 기울기(p)
for (const sd of SIDES) { const o = n => OFF[IDX[n + '.' + sd]], b = mul(add(o('ball_big'), o('ball_small')), 0.5), g = Math.min(...['heel', 'ball_big', 'ball_small'].map(q => o(q)[1])), v = sub(o('toe'), b); TOE0[sd] = {t: o('toe')[1] - g, b: b[1] - g, p: Math.atan2(v[1], Math.hypot(v[0], v[2])) * R2D}; }
function autoToes() {
  const P = n => S.P[IDX[n]];
  let g = Infinity; for (const sd of SIDES) for (const q of ['heel', 'ball_big', 'ball_small']) g = Math.min(g, P(q + '.' + sd)[1]);
  for (const sd of SIDES) { const k = 'foot.' + sd + '.toes', T = TOE0[sd];
    const b = mul(add(P('ball_big.' + sd), P('ball_small.' + sd)), 0.5), v = sub(P('toe.' + sd), b), pitch = Math.atan2(v[1], Math.hypot(v[0], v[2])) * R2D;
    const want = Math.min(T.p, Math.asin(Math.max(-1, Math.min(1, (T.t - Math.max(T.b, b[1] - g - TOE_PAD)) / (norm(v) || 1)))) * R2D);   // 발끝이 바닥에 얹히는 기울기 (발볼이 높을수록 가파름)
    AUTO[k] = Math.max(-TOE_BACK, Math.min(0, pitch - want)); }
}
function boneT() {
  autoToes();
  const off = S.P[0], T = [{R: I3(), t: [0,0,0]}], TS = [T[0]], J = n => S.P[IDX[n]];
  const T0 = [T[0]], TS0 = [T[0]], AL = [null];   // along(roll을 뼈를 따라 나눔)이 있는 뼈: 돌기 전 자세(T0·TS0)와 축·각도·머리 자리(AL). 나머지 뼈는 T·TS와 같음
  const ml = (x, y) => typeof x === 'number' ? (typeof y === 'number' ? x * y : y.map(v => v * x)) : typeof y === 'number' ? x.map(v => v * y) : x.map((v, i) => v * y[i]);
  const ex = e => typeof e === 'number' ? e : typeof e === 'string' ? J(e) : Array.isArray(e) ? e : e.sub ? sub(ex(e.sub[0]), ex(e.sub[1])) : e.add ? e.add.map(ex).reduce((a, b) => typeof a === 'number' ? a + b : add(a, b))
    : e.mid ? mul(add(ex(e.mid[0]), ex(e.mid[1])), 0.5) : e.mul ? ml(ex(e.mul[0]), ex(e.mul[1])) : e.unit ? unit(ex(e.unit)) : e.neg ? mul(ex(e.neg), -1)
    : e.cross ? cross(ex(e.cross[0]), ex(e.cross[1])) : e.reject ? reject(ex(e.reject[0]), unit(ex(e.reject[1]))) : mv(S.W[IDX[e.turn[0]]], ex(e.turn[1]));
  const about = (A, ph, X) => ({R: mm(A, X.R), t: add(mv(A, sub(X.t, ph)), ph)});
  for (const b of MESH.bones) {
    let X = T[b.parent]; const h = add(b.head, off), tl = add(b.tail, off);
    if (b.bend) {   // 손가락 등: 부모를 따른 뒤 제 머리 관절에서 축 둘레로 (drawsmith bodymesh bend와 같음)
      for (const bd of b.bend) {   // 여럿이면 적힌 순서대로 (벌림 다음 굽힘)
        const deg = bendAngle(bd.angle) * bd.factor;
        if (deg) X = about(axisAngle(mv(X.R, bd.axis), deg), add(mv(X.R, h), X.t), X);
      }
      T.push(X); TS.push(X); T0.push(X); TS0.push(X); AL.push(null); continue;
    }
    const ph = add(mv(X.R, h), X.t), cur = mv(X.R, sub(tl, h)), d = ex(b.dir);
    if (norm(cur) > 1e-12) X = about(rotBetweenPy(cur, d), ph, X);
    let al = null;
    if (b.roll) {
      const ax = unit(d), f = reject(mv(X.R, [0,0,1]), ax), g = reject(ex(b.roll), ax);
      if (norm(f) > 1e-9 && norm(g) > 1e-9) { const ang = Math.atan2(dot(cross(f, g), ax), dot(f, g)) * R2D * (b.twist ?? 1); X = about(axisAngle(ax, ang), ph, X); if (b.along && Math.abs(ang) > 1e-9) al = {ax, ang}; }
    }
    if (b.at) X = {R: X.R, t: add(X.t, sub(ex(b.at), add(mv(X.R, h), X.t)))};
    let XS = X;
    if (b.stretch) { const L0 = norm(sub(tl, h)); if (L0 > 1e-12) { const a0 = mul(sub(tl, h), 1 / L0), k = norm(sub(ex(b.stretch), add(mv(X.R, h), X.t))) / L0;
      const q = (b.girth ?? 1) * (k > 1e-9 ? Math.pow(k, -(b.volume ?? 0) / 2) : 1);   // 굵기: girth × k^(-volume/2)
      const Sm = [0,1,2].map(i => [0,1,2].map(j => (i === j ? q : 0) + (k - q) * a0[i] * a0[j]));
      XS = {R: mm(X.R, Sm), t: add(mv(X.R, sub(h, mv(Sm, h))), X.t)}; } }
    T.push(X); TS.push(XS);
    if (al) { al.piv = add(mv(X.R, h), X.t); const U = axisAngle(al.ax, -al.ang); T0.push(about(U, al.piv, X)); TS0.push(about(U, al.piv, XS)); } else { T0.push(X); TS0.push(XS); }
    AL.push(al);
  }
  return {T, TS, T0, TS0, AL};
}
function rodr(k, a, u) { const c = Math.cos(a), s = Math.sin(a), kd = dot(k, u); return add(add(mul(u, c), mul(cross(k, u), s)), mul(k, kd * (1 - c))); }
// bend 각도 (drawsmith bodymesh.bend_angle과 같은 문법): 숫자, {pose, default}, {value, default}, {add}, {mul}
function bendAngle(a) {
  if (typeof a === 'number') return a;
  if (a.add) return a.add.reduce((t, x) => t + bendAngle(x), 0);
  if (a.mul) return a.mul[0] * bendAngle(a.mul[1]);
  if (a.max) return Math.max(...a.max.map(bendAngle));
  if (a.min) return Math.min(...a.min.map(bendAngle));
  if (a.value !== undefined) { const v = (pose.values || {})[a.value]; return v !== undefined ? v : AUTO[a.value] !== undefined ? AUTO[a.value] : bendAngle(a.default ?? 0); }
  const r = (pose.rotations || {})[a.pose[0]] || {}; return r[a.pose[1]] !== undefined ? r[a.pose[1]] : bendAngle(a.default ?? 0);
}
function skin(out) {
  const {T, TS, T0, TS0, AL} = boneT(), off = S.P[0], n = MESH.count, V = MESH.V, BI = MESH.BI, BW = MESH.BW, HW = MESH.HW, K = MESH.K;
  MESH.boneT = T;   // 근육 층이 몸 메시 뼈의 굽힘을 읽음 (muscle.js musPose)
  const Rf = TS.map(x => [x.R[0][0], x.R[0][1], x.R[0][2], x.R[1][0], x.R[1][1], x.R[1][2], x.R[2][0], x.R[2][1], x.R[2][2], x.t[0], x.t[1], x.t[2]]);
  const sb = MESH.scale, hb = MESH.bones[sb.bone - 1], Th = T[sb.bone], piv = add(mv(Th.R, add(hb.head, off)), Th.t), kk = sb.factor - 1;
  for (let i = 0; i < n; i++) {
    const x = V[3*i] + off[0], y = V[3*i+1] + off[1], z = V[3*i+2] + off[2]; let ox = 0, oy = 0, oz = 0;
    for (let k = 0; k < K; k++) { const w = BW[K*i+k]; if (!w) continue; const r = Rf[BI[K*i+k]];
      ox += w * (r[0]*x + r[1]*y + r[2]*z + r[9]); oy += w * (r[3]*x + r[4]*y + r[5]*z + r[10]); oz += w * (r[6]*x + r[7]*y + r[8]*z + r[11]); }
    out[3*i] = ox; out[3*i+1] = oy; out[3*i+2] = oz;
  }
  // along: roll을 뼈를 따라 나눔 (drawsmith bodymesh.along_delta와 같은 계산). 다 돈 자리에서 정점마다 되돌릴 몫(B)만큼 뼈 축 둘레로 되돌림
  MESH.rolled = [];   // 이번 자세에서 뼈를 따라 나눈 돌림들: 근육 층이 살을 넓게 펼 때 풀었다가 다시 돌림 (muscle.js musRoll)
  for (const az of MESH.along || []) {
    const g = AL[az.b]; if (!g) continue; const X = TS[az.b], a = -g.ang / R2D;
    if (az.RI) MESH.rolled.push({ax: g.ax, piv: g.piv, ang: g.ang / R2D, I: az.RI, F: az.RF});
    for (let j = 0; j < az.I.length; j++) {
      const i = az.I[j], w = az.W[j], u = sub(add(mv(X.R, [V[3*i] + off[0], V[3*i+1] + off[1], V[3*i+2] + off[2]]), X.t), g.piv), r = rodr(g.ax, a * az.B[j], u);
      out[3*i] += w * (r[0] - u[0]); out[3*i+1] += w * (r[1] - u[1]); out[3*i+2] += w * (r[2] - u[2]);
    }
  }
  // keep: 크게 굽힌 관절의 섞임 정점을 관절 둘레로 돌려 섞음 (drawsmith bodymesh.keep_delta와 같은 계산). 이 뼈는 돌기 전 자세로 봄
  for (const kz of MESH.keep || []) {
    const Xp = TS[kz.p], Xc = TS0[kz.c], Rr = mm(T0[kz.c].R, tr(T[kz.p].R)), hb = MESH.bones[kz.c - 1];
    const piv = add(mv(T[kz.c].R, add(hb.head, off)), T[kz.c].t);
    const th = Math.acos(Math.max(-1, Math.min(1, (Rr[0][0] + Rr[1][1] + Rr[2][2] - 1) / 2)));
    let ax = [Rr[2][1] - Rr[1][2], Rr[0][2] - Rr[2][0], Rr[1][0] - Rr[0][1]]; const an = norm(ax);
    if (th < 1e-9 || an < 1e-12) continue; ax = mul(ax, 1 / an);
    const g = kz.A ? Math.abs(dot(ax, mv(T[kz.p].R, kz.A))) : 1;   // axis: 이 축 둘레로 도는 몫만큼만
    for (let j = 0; j < kz.I.length; j++) {
      const i = kz.I[j], f = kz.F[j], v = [V[3*i] + off[0], V[3*i+1] + off[1], V[3*i+2] + off[2]];
      const a = add(mv(Xp.R, v), Xp.t), c = add(mv(Xc.R, v), Xc.t), u = sub(a, piv), rest = sub(sub(c, piv), mv(Rr, u));
      const lin = add(mul(a, 1 - f), mul(c, f)), sl = add(add(piv, rodr(ax, f * th, u)), mul(rest, f));
      const q = (kz.M ? kz.M[j] : 1) * g;   // where: 타원체 안만
      out[3*i] += q * (sl[0] - lin[0]); out[3*i+1] += q * (sl[1] - lin[1]); out[3*i+2] += q * (sl[2] - lin[2]);
    }
  }
  // correct: 크게 든 자세에서 다듬어 둔 모양을 뼈 방향에 따라 섞음 (drawsmith bodymesh correct와 같은 계산)
  for (const cz of MESH.correct || []) {
    const Rp = cz.p ? T[cz.p].R : I3(), Rc = cz.c ? T0[cz.c].R : I3(), rel = unit(mv(tr(Rp), mv(Rc, cz.r))), sg = cz.s * Math.PI / 180;
    const g = d => Math.exp(-Math.pow(Math.acos(Math.max(-1, Math.min(1, dot(rel, d)))) / sg, 2));
    const gs = cz.K.map(k => g(k.d)), tot = Math.max(1, gs.reduce((a, b) => a + b, 0) + g(cz.r));
    cz.K.forEach((k, j) => {
      const q = gs[j] / tot; if (q <= 1e-6) return;
      for (let a = 0; a < k.I.length; a++) {
        const i = k.I[a], v = mv(Rp, [k.D[3*a], k.D[3*a+1], k.D[3*a+2]]);
        out[3*i] += q * v[0]; out[3*i+1] += q * v[1]; out[3*i+2] += q * v[2];
      }
    });
  }
  for (let i = 0; i < n; i++) {
    const s = 1 + kk * HW[i];
    out[3*i] = piv[0] + (out[3*i] - piv[0]) * s; out[3*i+1] = piv[1] + (out[3*i+1] - piv[1]) * s; out[3*i+2] = piv[2] + (out[3*i+2] - piv[2]) * s;
  }
  return out;
}
const BASE = [0.74, 0.72, 0.70], SELC = [0.95, 0.62, 0.25], BADC = [0.86, 0.25, 0.16];
function paint(bad) {
  if (!MESH) return; const c = geo.attributes.color.array, PJ = MESH.PJ, si = sel ? IDX[sel] : -1;
  for (let i = 0; i < MESH.total; i++) { const j = PJ[i], col = bad.has(j) ? BADC : j === si ? SELC : BASE; c[3*i] = col[0]; c[3*i+1] = col[1]; c[3*i+2] = col[2]; }
  geo.attributes.color.needsUpdate = true; headPaint(j => bad.has(j) ? BADC : j === si ? SELC : BASE);
}
(async () => {
  try {
    const r = await fetch(new URLSearchParams(location.search).get('mesh') || 'mesh.json'); const total = +r.headers.get('content-length') || 0, rd = r.body.getReader(), parts = []; let got = 0;
    for (;;) { const {done, value} = await rd.read(); if (done) break; parts.push(value); got += value.length; $('load').textContent = `몸 불러오는 중… ${(got / 1e6).toFixed(1)}${total ? ' / ' + (total / 1e6).toFixed(1) : ''} MB`; }
    const m = JSON.parse(new TextDecoder().decode(await new Blob(parts).arrayBuffer()));
    MESH = {count: m.count, K: m.K || 6, bones: m.bones, scale: m.scale, keep: (m.keep || []).map(z => ({p: z.p, c: z.c, I: b64(z.I, Uint16Array), F: b64(z.F, Float32Array), M: z.M ? b64(z.M, Float32Array) : null, A: z.A || null})), along: (m.along || []).map(z => ({b: z.b, I: b64(z.I, Uint16Array), B: b64(z.B, Float32Array), W: b64(z.W, Float32Array), RI: z.RI && b64(z.RI, Uint16Array), RF: z.RF && b64(z.RF, Float32Array)})), correct: (m.correct || []).map(z => ({p: z.p, c: z.c, r: z.r, s: z.s, K: z.K.map(k => ({d: k.d, I: b64(k.I, Uint16Array), D: b64(k.D, Float32Array)}))})), V: b64(m.V, Float32Array), I: b64(m.I, Uint16Array), BI: b64(m.BI, Uint8Array), BW: b64(m.BW, Float32Array), HW: b64(m.HW, Float32Array), PJ: b64(m.PJ, Uint8Array)};
    MESH.extra = {lm: m.landmarks || {}, vid: m.vid ? b64(m.vid, Uint16Array) : null, unit: m.unit || 1};   // 당기기 붓: 표시 정점, 원래 정점 번호, 몸 단위
    MUS = musLoad(m.muscle); if (MUS) $('musbox').hidden = false;
    const st0 = D.start || (MUS && MUS.start); if (MUS && st0) { const em = $('mus_m'), ef = $('mus_f'); em.value = st0[0]; ef.value = st0[1]; MUSC = +em.value; FAT = +ef.value; $('mus_m_o').value = MUSC.toFixed(2); $('mus_f_o').value = FAT.toFixed(2); }   // 근육 자료가 준 처음 값
    if (MUS && MUS.fat.steps.length) {   // 근육 자료가 준 체지방 단계 (이름, 체지방 값): 단추로 바로 옮김
      const box = $('mus_steps'), el = $('mus_f'); box.hidden = false;
      for (const [name, v] of MUS.fat.steps) { const b = document.createElement('button'); b.textContent = name; b.dataset.v = v; b.onclick = () => { el.value = v; el.dispatchEvent(new Event('input')); }; box.appendChild(b); }
      markMusBtns(); }
    if (MUS && MUS.builds.length) {   // 근육 자료가 준 체형 (이름, 근육량, 체지방): 단추로 두 값을 한꺼번에 옮김
      const box = $('mus_builds'); box.hidden = false;
      for (const [name, mv, fv] of MUS.builds) { const b = document.createElement('button'); b.textContent = name; b.dataset.m = mv; b.dataset.f = fv; b.onclick = () => setBuild(mv, fv); box.appendChild(b); }
      markMusBtns(); }
    const FN = MUS && MUS.fine ? MUS.fine : null; MESH.total = m.count + (FN ? FN.n : 0);   // 잘게 나눈 자리의 새 정점은 원래 정점 뒤에
    if (FN) { const PJ = new Uint8Array(MESH.total); PJ.set(MESH.PJ); for (let j = 0; j < FN.n; j++) PJ[m.count + j] = PJ[FN.P[2*j]]; MESH.PJ = PJ; }
    geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.BufferAttribute(new Float32Array(3 * MESH.total), 3));
    geo.setAttribute('color', new THREE.BufferAttribute(new Float32Array(3 * MESH.total), 3));
    geo.setIndex(new THREE.BufferAttribute(FN ? FN.T : MESH.I, 1));
    body = new THREE.Mesh(geo, new THREE.MeshStandardMaterial({vertexColors: true, roughness: .78, metalness: 0}));
    musTexInit(geo, body.material, () => { need = true; }); scene.add(body); $('load').remove(); update();
    if (D.head) headLoad(new URLSearchParams(location.search).get('head') || D.head).then(() => D.hair && hairLoad(new URLSearchParams(location.search).get('hair') || D.hair)).then(() => D.expr && exprLoad(new URLSearchParams(location.search).get('expr') || D.expr)).then(() => { need = true; }).catch(e => setMsg('머리 메시를 못 불러와 몸 메시의 머리로 봅니다 (' + e.message + ')'));
  } catch (e) { $('load').textContent = '몸 메시를 못 불러왔습니다. 뼈대로 봅니다.'; bones.visible = true; $('t_bone').classList.add('on'); $('t_mesh').classList.remove('on'); }
})();
// ---------- 갱신 ----------
let C = null, need = true, SHOWN = null;   // SHOWN: 살찐 몸에서 팔을 벌려 그린 뼈대 (없으면 null). 끄는 공을 보이는 손에 맞춤
function update() {
  C = checks();
  $('checks').innerHTML = C.out.map(([t, k]) => `<li class="${k}">${t}</li>`).join(''); showCom();
  // B: 뼈로만 옮긴 살 (근육·살을 얹기 전). 맞닿은 살이 물러날 자리
  if (MESH) { const X = geo.attributes.position.array; let V = skin(X.subarray(0, 3 * MESH.count)); const B = MESH.base || (MESH.base = new Float32Array(3 * MESH.count)), S0 = S; B.set(V); V = muscleLayer(V);
    const So = armsOut(V); if (So) { S = So; V = skin(X.subarray(0, 3 * MESH.count)); B.set(V); V = muscleLayer(V); }   // 살찐 몸에서 팔이 살에 묻히면, 팔을 그만큼 벌린 뼈대로 살만 다시 (자세 값은 그대로)
    contact(V, B); musFine(X); scPost(X); musPolish(X); headUpdate(X); SHOWN = So; S = S0; geo.attributes.position.needsUpdate = true; geo.computeVertexNormals(); headNormals(); geo.computeBoundingSphere(); paint(C.bad); }
  const bp = boneGeo.attributes.position.array; let k = 0;
  for (let i = 1; i < N.length; i++) { const a = S.P[PAR[i]], b = S.P[i]; bp.set(a, k); bp.set(b, k + 3); k += 6; }
  boneGeo.attributes.position.needsUpdate = true;
  const g = C.sp.g; ground.position.set(S.P[0][0], g, S.P[0][2]);
  const pts = C.sp.hull, pos = [];
  for (let i = 1; i < pts.length - 1; i++) for (const q of [pts[0], pts[i], pts[i+1]]) pos.push(q[0], g + 0.01, q[1]);
  hullGeo.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
  const col = C.ok ? 0x2f8a57 : 0xc8371e; hullMat.color.set(col); comBall.material.color.set(col); plumb.material.color.set(col);
  comBall.position.set(...C.c); plumbGeo.setFromPoints([new THREE.Vector3(...C.c), new THREE.Vector3(C.c[0], g, C.c[2])]); plumb.computeLineDistances();
  for (const h of handles) h.m.position.set(...handlePos(h));
  let tn = null; for (const nm of Object.keys(CH)) { if (!pose.ik[nm]) continue; const gap = norm(sub(pose.ik[nm].target, S.P[CH[nm][2]]));
    if (gap > 0.01 && (nm === tetherNm || locks.has(N[CH[nm][2]]))) { tn = nm; if (nm === tetherNm) break; } }
  tether.visible = !!tn; if (tn) { tetherGeo.setFromPoints([new THREE.Vector3(...pose.ik[tn].target), new THREE.Vector3(...S.P[CH[tn][2]])]); tether.computeLineDistances(); }
  need = true;
}
function handlePos(h) { const mv_ = i => SHOWN ? sub(SHOWN.P[i], S.P[i]) : [0, 0, 0]; if (h.kind === 'target') return add(pose.ik[h.nm].target, mv_(CH[h.nm][2])); if (h.kind === 'pole') return add(S.P[CH[h.nm][1]], mv_(CH[h.nm][1])); if (h.kind === 'acro') return acroPos(h.nm); if (h.kind === 'tip') { const [sd, f] = h.nm.split('.'), p = tipPos(sd, f), w = IDX['wrist.' + sd]; if (!p) return S.P[0]; return SHOWN ? add(SHOWN.P[w], mv(SHOWN.W[w], mv(tr(S.W[w]), sub(p, S.P[w])))) : p; } if (h.kind === 'spine' || h.kind === 'nape') return S.P[IDX[h.nm]]; return S.P[0]; }
let fitted = false;
function resize() {
  const w = cvs.clientWidth, h = cvs.clientHeight; renderer.setSize(w, h, false); cam.aspect = w / h; cam.updateProjectionMatrix();
  const iw = Math.max(72, Math.round(w * 0.15)), ih = Math.round(Math.min(h * 0.4, iw * 2.1));
  if (!fitted) { fitted = true; setYaw(45, 8, 19 * Math.max(1, 0.85 / cam.aspect)); }
  insets.forEach((s, i) => { s.rect = {x: 10 + i * (iw + 8), y: 10, w: iw, h: ih}; Object.assign(s.el.style, {left: s.rect.x + 'px', top: s.rect.y + 'px', width: iw + 'px', height: ih + 'px'});
    const a = iw / ih, half = 4.6; Object.assign(s.cam, {left: -half * a, right: half * a, top: half, bottom: -half}); s.cam.updateProjectionMatrix(); });
  need = true;
}
new ResizeObserver(resize).observe(cvs);
function render() {
  requestAnimationFrame(render);
  if (!need) return; need = false;
  const w = cvs.clientWidth, h = cvs.clientHeight, sc = cam.position.distanceTo(orbit.target) * 0.012;
  for (const hd of handles) { let f = 1;
    if (hidden) { const s = toScreen(handlePos(hd)), d = ptr ? Math.hypot(s[0] - ptr.x, s[1] - ptr.y) : 1e9; f = d < 90 ? 1 : d < 150 ? (150 - d) / 60 : 0; }
    if (hd.kind === 'tip') f = sel === 'wrist.' + hd.nm.split('.')[0] ? 1 : 0;   // 손가락 끝 공은 그 손목을 골랐을 때만
    hd.m.material.opacity = 0.92 * f; hd.m.scale.setScalar((hd.kind === 'pole' ? sc * 0.85 : hd.kind === 'tip' ? sc * 0.4 : hd.kind === 'spine' ? sc * 0.6 : hd.kind === 'nape' ? sc * 0.7 : sc) * (0.6 + 0.4 * f)); hd.m.visible = showH && f > 0.02; }
  lightFollow(orbit.target); renderer.setViewport(0, 0, w, h); renderer.setScissorTest(false); renderer.render(scene, cam);
  const gh = gizmo.getHelper(), gv = gh.visible; gh.visible = false;
  for (const hd of handles) hd.m.scale.multiplyScalar(0.7);
  for (const s of insets) { if (!s.rect) continue; const r = s.rect, y = h - r.y - r.h;
    s.cam.position.y = s.cam.position.y; renderer.setScissorTest(true); renderer.setScissor(r.x, y, r.w, r.h); renderer.setViewport(r.x, y, r.w, r.h);
    renderer.setClearColor(0x000000, 0.04); renderer.clear(); renderer.render(scene, s.cam); }
  renderer.setScissorTest(false); renderer.setClearColor(0x000000, 0); gh.visible = gv;
}
orbit.addEventListener('change', () => need = true); gizmo.addEventListener('change', () => need = true);
let showH = true, hidden = false, ptr = null;
// ---------- 부위 고르기·돌리기 ----------
const CURVE = pose.curves[0].joints;
const KOJ = {pelvis: '골반', waist: '허리', chest: '가슴', neck: '목', head: '머리', clavicle: '견갑·쇄골', shoulder: '어깨', elbow: '팔꿈치', wrist: '손목', hip: '엉덩이', knee: '무릎', ankle: '발목'};
const jname = n => { const [b, s] = n.split('.'); return (s ? KO[s] : '') + KOJ[b]; };
const FREE = {clavicle: ['flex', 'abduct', 'twist'], wrist: ['flex', 'abduct'], ankle: ['flex', 'abduct', 'twist']};   // 손목 비틀림은 아래팔(팔꿈치 비틀림)이 맡음
const AXK = {flex: '굽힘', abduct: '벌림', twist: '비틀림'};
const SPJ = ['pelvis', 'waist', 'chest', 'neck', 'head'];
const axLabel = (n, a) => n && n.startsWith('ankle.') ? {flex: '굽힘 (+ 발등 쪽)', abduct: '발끝 돌림 (+ 바깥)', twist: '옆 기울기 (− 안쪽 들림)'}[a] : n && n.startsWith('clavicle.') ? {flex: '올림', abduct: '앞뒤', twist: '비틀림'}[a] : SPJ.includes(n) ? {flex: '숙임', abduct: '옆 기울기', twist: '비틀림'}[a] : AXK[a];
const ikOf = n => { for (const [nm, ch] of Object.entries(CH)) { const k = ch.indexOf(IDX[n]); if (k >= 0) return [nm, k]; } return null; };
const childOf = n => { const k = CURVE.indexOf(n); if (k >= 0) return IDX[CURVE[k + 1]]; const ik = ikOf(n); if (ik && ik[1] < 2) return CH[ik[0]][ik[1] + 1]; return N.findIndex((x, i) => PAR[i] === IDX[n]); };
function syncProxy() {
  if (!sel) { gizmo.detach(); need = true; return; }
  const W = mm(S.W[IDX[sel]], FR[IDX[sel]]), m = new THREE.Matrix4().set(W[0][0], W[0][1], W[0][2], 0, W[1][0], W[1][1], W[1][2], 0, W[2][0], W[2][1], W[2][2], 0, 0, 0, 0, 1);
  proxy.position.set(...S.P[IDX[sel]]); proxy.quaternion.setFromRotationMatrix(m);   // 고리 축 = 관절 축 (빨강 굽힘 x, 초록 뼈 y, 파랑 벌림 z) proxy.updateMatrixWorld();
  if (locks.has(sel) && !sel.startsWith('ankle') && !sel.startsWith('wrist')) gizmo.detach(); else gizmo.attach(proxy);
  need = true;
}
function select(n) {
  sel = n; $('selname').textContent = n ? jname(n) : '없음';
  $('selhint').textContent = !n ? '몸을 눌러 부위를 고르세요.' : locks.has(n) ? (/^(ankle|wrist)/.test(n) ? '잠김: 몸을 움직여도 이 손·발은 제자리에 있습니다. 고리로는 돌릴 수 있습니다.' : '잠김: 고리가 꺼져 있습니다.') : '고리를 끌어 돌립니다. 빨강 = 굽힘 축, 초록 = 비틀림(뼈 방향), 파랑 = 벌림 축.';
  $('lock').textContent = n && locks.has(n) ? '잠금 풀기' : '잠그기'; $('lock').disabled = !n;
  refreshSliders(); syncProxy(); if (C) paint(C.bad); if ($('parts').firstChild) markPart();
}
function decompose(R, a) {
  const tr0 = R[0][0] + R[1][1] + R[2][2]; let w, x, y, z;
  if (tr0 > 0) { const s = Math.sqrt(tr0 + 1) * 2; w = s / 4; x = (R[2][1] - R[1][2]) / s; y = (R[0][2] - R[2][0]) / s; z = (R[1][0] - R[0][1]) / s; }
  else if (R[0][0] > R[1][1] && R[0][0] > R[2][2]) { const s = Math.sqrt(1 + R[0][0] - R[1][1] - R[2][2]) * 2; w = (R[2][1] - R[1][2]) / s; x = s / 4; y = (R[0][1] + R[1][0]) / s; z = (R[0][2] + R[2][0]) / s; }
  else if (R[1][1] > R[2][2]) { const s = Math.sqrt(1 + R[1][1] - R[0][0] - R[2][2]) * 2; w = (R[0][2] - R[2][0]) / s; x = (R[0][1] + R[1][0]) / s; y = s / 4; z = (R[1][2] + R[2][1]) / s; }
  else { const s = Math.sqrt(1 + R[2][2] - R[0][0] - R[1][1]) * 2; w = (R[1][0] - R[0][1]) / s; x = (R[0][2] + R[2][0]) / s; y = (R[1][2] + R[2][1]) / s; z = s / 4; }
  const tw = 2 * Math.atan2(x * a[0] + y * a[1] + z * a[2], w) * R2D, t = ((tw + 540) % 360) - 180;
  return [mm(R, axisAngle(a, -t)), t];
}
const rotAbout = (q, c, R) => add(c, mv(R, sub(q, c)));
const carry = (names, c, R) => { for (const nm of names) { const e = N[CH[nm][2]]; if (locks.has(e)) continue; pose.ik[nm].target = rotAbout(pose.ik[nm].target, c, R); pose.ik[nm].pole = mv(R, pose.ik[nm].pole); } };
const rot = n => (pose.rotations[n] = pose.rotations[n] || {});
// ---------- 손 ----------
// 값 이름: hand.<쪽>.<손가락> (굽힘 묶음), .<손가락>.1/.2/.3 (마디 몫), .spread (전체 벌림), .<손가락>.spread, .thumb.lift/.cross/.opp (엄지 뿌리 세 축).
// 값이 없으면 몸 파일 bend의 기본값 (휴식 손). 몸 파일에 없는 값 이름은 칸을 감춤.
const FNUM = {thumb: 1, index: 2, middle: 3, ring: 4, little: 5};
const hk = (sd, k) => 'hand.' + sd + '.' + k;
function valNode(key) { if (!MESH) return null; let hit = null;
  const walk = a => { if (!a || typeof a !== 'object' || hit) return; if (a.value === key) { hit = a; return; } if (a.add) a.add.forEach(walk); if (a.mul) walk(a.mul[1]); if (a.default) walk(a.default); };
  for (const b of MESH.bones) for (const e of (b.bend || [])) walk(e.angle); return hit; }
const hasV = (sd, k) => !!valNode(hk(sd, k));
function getV(sd, k) { const v = (pose.values || {})[hk(sd, k)]; if (v !== undefined) return v; const nd = valNode(hk(sd, k)); return nd ? bendAngle(nd.default ?? 0) : 0; }
function restV(sd, k) { const nd = valNode(hk(sd, k)); if (!nd) return 0; const keep = pose.values, ht = pose.rotations['hand_tip.' + sd]; pose.values = {}; if (ht) delete pose.rotations['hand_tip.' + sd];
  const v = bendAngle(nd.default ?? 0); pose.values = keep; if (ht) pose.rotations['hand_tip.' + sd] = ht; return v; }
function setV(sd, k, v) {
  pose.values = pose.values || {}; const ht = pose.rotations['hand_tip.' + sd];
  if (ht && ht.flex !== undefined) { for (const g of Object.keys(FNUM)) if (pose.values[hk(sd, g)] === undefined) pose.values[hk(sd, g)] = Math.round(getV(sd, g)); delete pose.rotations['hand_tip.' + sd]; }
  const r = handRange(k); if (r) v = Math.max(r[0], Math.min(r[1], v));
  pose.values[hk(sd, k)] = Math.round(v * 10) / 10;
}
const fingerVal = (sd, f) => getV(sd, f), setFinger = (sd, f, v) => setV(sd, f, v), spreadVal = sd => getV(sd, 'spread');
const clearHand = sd => { for (const k of Object.keys(pose.values || {})) if (k.startsWith('hand.' + sd + '.')) delete pose.values[k]; delete pose.rotations['hand_tip.' + sd]; };
// 손가락 끝 (끝 마디 꼬리)
function tipPos(sd, f) {
  if (!MESH) return null; const {T} = boneT(), S2 = sd === 'left' ? 'L' : 'R', k = MESH.bones.findIndex(x => x.name === 'finger' + FNUM[f] + '-3.' + S2);
  if (k < 0) return null; const b = MESH.bones[k], X = T[k + 1], off = S.P[0]; return add(mv(X.R, add(b.tail, off)), X.t);
}
// 손가락 마디 선분 (뼈 머리→꼬리)과 굵기: 겹침·손바닥 관통 검사용
let FRAD = null;
function fingerRadii() {   // 쉬는 메시에서 뼈마다 주로 붙은 정점의 축까지 거리 중앙값
  if (FRAD || !MESH) return FRAD; FRAD = {}; const acc = {}, K = MESH.K;
  for (let i = 0; i < MESH.count; i++) { let bw = 0, bi = -1; for (let k = 0; k < K; k++) if (MESH.BW[K*i+k] > bw) { bw = MESH.BW[K*i+k]; bi = MESH.BI[K*i+k]; }
    const b = MESH.bones[bi - 1]; if (!b || !/^finger/.test(b.name) || bw < 0.6) continue;
    const p = [MESH.V[3*i], MESH.V[3*i+1], MESH.V[3*i+2]], a = sub(b.tail, b.head), t = Math.max(0, Math.min(1, dot(sub(p, b.head), a) / dot(a, a)));
    (acc[b.name] = acc[b.name] || []).push(norm(sub(p, add(b.head, mul(a, t))))); }
  for (const [n, d] of Object.entries(acc)) { d.sort((x, y) => x - y); FRAD[n] = d[d.length >> 1]; } return FRAD;
}
function fingerSegs(sd) {
  const {T} = boneT(), S2 = sd === 'left' ? 'L' : 'R', off = S.P[0], R = fingerRadii(), out = {};
  MESH.bones.forEach((b, k) => { const m = /^finger(\d)-(\d)\.(L|R)$/.exec(b.name); if (!m || m[3] !== S2) return; const X = T[k + 1];
    (out[m[1]] = out[m[1]] || [])[+m[2] - 1] = {a: add(mv(X.R, add(b.head, off)), X.t), b: add(mv(X.R, add(b.tail, off)), X.t), r: R[b.name] || 0.03}; });
  return out;
}
function segDist(p1, q1, p2, q2) {   // 두 선분 사이 가장 가까운 거리
  const d1 = sub(q1, p1), d2 = sub(q2, p2), r = sub(p1, p2), a = dot(d1, d1), e = dot(d2, d2), f = dot(d2, r), c = dot(d1, r), b = dot(d1, d2), den = a * e - b * b;
  let s = den > 1e-12 ? Math.max(0, Math.min(1, (b * f - c * e) / den)) : 0, t = (b * s + f) / e;
  if (t < 0) { t = 0; s = Math.max(0, Math.min(1, -c / a)); } else if (t > 1) { t = 1; s = Math.max(0, Math.min(1, (b - c) / a)); }
  return norm(sub(add(p1, mul(d1, s)), add(p2, mul(d2, t))));
}
// 이웃 손가락 파고듦: (굵기 합 - 거리)/굵기 합 의 최대 (0 = 닿음, + = 파고듦). 앞뒤로 비켜 지나가는 꼬기는 거리가 벌어져 걸리지 않음.
function fingerOverlap(sd) {
  const G = fingerSegs(sd); let worst = [-1, ''];
  for (const [f, g] of [['2', '3'], ['3', '4'], ['4', '5']]) { if (!G[f] || !G[g]) continue;
    for (const A of G[f].slice(1)) for (const B of G[g].slice(1)) { const rr = A.r + B.r, o = (rr - segDist(A.a, A.b, B.a, B.b)) / rr; if (o > worst[0]) worst = [o, f + g]; } }
  return worst;
}
function thumbOverlap(sd) {   // 엄지 가운데·끝 마디가 다른 손가락을 파고든 정도 (같은 잣대)
  const G = fingerSegs(sd); let worst = [-1, '']; if (!G['1']) return worst;
  for (const f of ['2', '3', '4', '5']) { if (!G[f]) continue; for (const A of G['1'].slice(1)) for (const B of G[f]) { const rr = A.r + B.r, o = (rr - segDist(A.a, A.b, B.a, B.b)) / rr; if (o > worst[0]) worst = [o, '1' + f]; } }
  return worst;
}
// 손끝이 손바닥에 묻힌 깊이: 손목·검지 너클·소지 너클이 이루는 손바닥 가운데 면에서 손등 쪽으로 몇 굵기(끝 마디 굵기)인가.
// 손끝이 너클보다 손목 쪽(손바닥 위)에 있을 때만 잼 (편 손가락은 null). 주먹 손끝은 손바닥 겉면에 닿아야 하므로 -1.8 근처,
// -0.8을 넘으면 손끝이 손등 쪽으로 뚫고 나온다 (주먹 92에서 +0.6~+1.7: 손등에 뾰족한 혹).
const PALM_TIP = -1.8, PALM_WARN = -0.8;
function palmDepth(sd, f) { const G = fingerSegs(sd), g = G[FNUM[f]], W = S.P[IDX['wrist.' + sd]]; if (!g || !G['2'] || !G['5']) return null;
  const n = mul(unit(cross(sub(G['2'][0].a, W), sub(G['5'][0].a, W))), sd === 'left' ? 1 : -1), tip = g[2].b;
  if (dot(sub(tip, g[0].a), unit(sub(g[0].a, W))) > 0) return null; return dot(sub(tip, g[0].a), n) / g[2].r; }
function fitCurl(sd, f, target = PALM_TIP) {   // 이 손가락 굽힘을 손끝이 손바닥 겉면에 닿는 값으로 (반으로 나눠 찾음)
  let lo = 40, hi = 100; const d = v => { setV(sd, f, v); const x = palmDepth(sd, f); return x === null ? -99 : x; };
  if (d(hi) <= target) return hi; for (let k = 0; k < 9; k++) { const m = (lo + hi) / 2; if (d(m) > target) hi = m; else lo = m; } setV(sd, f, lo); return lo; }
// 접은 손가락끼리 붙이기: 이웃한 접은 손가락의 뿌리·가운데 마디 사이 틈(굵기 합의 몫)이 FIST_GAP이 되게 벌림 값을 맞춤.
// 굽히는 축이 손가락마다 달라, 벌림 0으로 접으면 손가락이 서로 벌어지고 너클이 따로 놂 (주먹이 갈퀴처럼 보임).
const FIST_GAP = -0.08;
function fingerGaps(sd, pairs) { const G = fingerSegs(sd), out = [];
  for (const [f, g] of pairs) { const A = G[FNUM[f]], B = G[FNUM[g]]; if (!A || !B) continue; for (const k of [0, 1]) { const rr = A[k].r + B[k].r; out.push((segDist(A[k].a, A[k].b, B[k].a, B[k].b) - rr) / rr); } }
  return out; }
function fitSpread(sd, curled) {   // curled: 주먹으로 접은 손가락 이름들
  const F = ['index', 'middle', 'ring', 'little'], pairs = [];
  for (let i = 0; i + 1 < F.length; i++) if (curled.includes(F[i]) && curled.includes(F[i + 1])) pairs.push([F[i], F[i + 1]]);
  const P = curled.filter(f => f !== 'middle' || !curled.includes('index') || !curled.includes('ring')).map(f => f + '.spread').filter(k => hasV(sd, k)); if (!pairs.length || !P.length) return;
  const cost = () => { let c = 0; for (const x of fingerGaps(sd, pairs)) c += (x - FIST_GAP) ** 2; for (const k of P) c += 1e-5 * getV(sd, k) ** 2; return c; };
  let c0 = cost();
  for (const st of [4, 2, 1]) for (let sw = 0; sw < 12; sw++) { let better = false;
    for (const k of P) for (const sg of [1, -1]) { const v = getV(sd, k); setV(sd, k, v + sg * st); if (getV(sd, k) === v) continue; const c1 = cost(); if (c1 < c0 - 1e-9) { c0 = c1; better = true; } else setV(sd, k, v); }
    if (!better) break; }
}
let FISTC = {};   // 쪽마다 주먹 굽힘 (휴식 손 마디 몫에서 손끝이 손바닥에 닿는 값). 손 모양이 몸마다 달라 처음 쓸 때 잼
function fistOf(sd, f) { if (f === 'thumb') return FIST.thumb; const key = sd + f; if (FISTC[key] !== undefined) return FISTC[key];
  const keep = clone(pose.values || {}), ht = pose.rotations['hand_tip.' + sd]; clearHand(sd); const v = fitCurl(sd, f); pose.values = keep; if (ht) pose.rotations['hand_tip.' + sd] = ht; return FISTC[key] = v; }
function handWarn() {   // 검사 목록용: 손가락끼리 깊게 파고듦 (0.35 = 굵기 합의 35%)
  const out = [], FN = {1: '엄지', 2: '검지', 3: '중지', 4: '약지', 5: '소지'};
  if (!MESH) return out;
  for (const sd of ['left', 'right']) for (const [o, pr] of [fingerOverlap(sd), thumbOverlap(sd)]) if (o > 0.35) out.push([(sd === 'left' ? '왼' : '오른') + '손: ' + FN[pr[0]] + '·' + FN[pr[1]] + '이 서로 파고듦', 'bad']);
  for (const sd of ['left', 'right']) { const bad = ['index', 'middle', 'ring', 'little'].filter(f => { const x = palmDepth(sd, f); return x !== null && x > PALM_WARN; });
    if (bad.length) out.push([(sd === 'left' ? '왼' : '오른') + '손: ' + bad.map(f => FN[FNUM[f]]).join('·') + ' 끝이 손등 쪽으로 뚫고 나옴 (덜 굽히세요)', 'bad']); }
  return out;
}
// 쥐기: 0 = 휴식 손, 100 = 주먹. 손가락마다 휴식 값과 주먹 값 사이를 고르게 나눔 (마디 몫은 그대로).
const FIST = {thumb: 45, index: 92, middle: 92, ring: 92, little: 92};
function gripOf(sd) { let t = 0; for (const f of Object.keys(FNUM)) { const r = restV(sd, f); t += Math.max(0, Math.min(1, (fingerVal(sd, f) - r) / ((fistOf(sd, f) - r) || 1))); } return 100 * t / 5; }
function setGrip(sd, g) { for (const f of Object.keys(FNUM)) { const r = restV(sd, f), F = fistOf(sd, f); setFinger(sd, f, r + (F - r) * Math.max(0, Math.min(100, g)) / 100); } }
// 끝 공 끌기: 손가락은 굽힘·벌림, 엄지는 들기·가로지르기·굽힘으로 끝을 따라가게 (감쇠 최소제곱, 범위 안)
const TIPP = {thumb: ['thumb.lift', 'thumb.cross', 'thumb'], index: ['index', 'index.spread'], middle: ['middle', 'middle.spread'], ring: ['ring', 'ring.spread'], little: ['little', 'little.spread']};
function moveTip(sd, f, goal, params, iters = 6) {
  const P = (params || TIPP[f]).filter(k => hasV(sd, k));
  for (let it = 0; it < iters; it++) {
    const p0 = tipPos(sd, f), e = sub(goal, p0); if (norm(e) < 1e-4) break;
    const Jc = P.map(k => { const v = getV(sd, k); setV(sd, k, v + 2); const p1 = tipPos(sd, f); const dv = getV(sd, k) - v; setV(sd, k, v); return dv ? mul(sub(p1, p0), 1 / dv) : [0, 0, 0]; });
    // (JᵀJ + λI) x = Jᵀe
    const n = P.length, A = P.map((_, i) => P.map((_, j) => dot(Jc[i], Jc[j]) + (i === j ? 1e-4 : 0))), bb = P.map((_, i) => dot(Jc[i], e));
    for (let i = 0; i < n; i++) { for (let j = i + 1; j < n; j++) { const m = A[j][i] / A[i][i]; for (let k = i; k < n; k++) A[j][k] -= m * A[i][k]; bb[j] -= m * bb[i]; } }
    const x = Array(n).fill(0); for (let i = n - 1; i >= 0; i--) { let t = bb[i]; for (let k = i + 1; k < n; k++) t -= A[i][k] * x[k]; x[i] = t / A[i][i]; }
    P.forEach((k, i) => setV(sd, k, getV(sd, k) + Math.max(-15, Math.min(15, x[i]))));
  }
}
function dragTip(sd, f, dw) { const p = tipPos(sd, f); if (p) moveTip(sd, f, add(p, dw), null, 2); }
// 맞대기: 엄지 끝과 손가락 끝을 닿게 (둘 다 움직임, 닿는 거리 = 두 끝 굵기 합의 0.8)
function touchTips(sd, f) {
  const R = fingerRadii(), S2 = sd === 'left' ? 'L' : 'R', gap = 0.8 * ((R['finger1-3.' + S2] || 0.03) + (R['finger' + FNUM[f] + '-3.' + S2] || 0.03));
  for (let it = 0; it < 6; it++) {
    const a = tipPos(sd, 'thumb'), b = tipPos(sd, f), d = sub(b, a), L = norm(d); if (Math.abs(L - gap) < 0.003) break;
    const mid = add(a, mul(d, 0.5)), u = mul(d, 1 / (L || 1));
    moveTip(sd, 'thumb', sub(mid, mul(u, gap / 2)), ['thumb.lift', 'thumb.cross', 'thumb', 'thumb.opp'], 3);
    moveTip(sd, f, add(mid, mul(u, gap / 2)), [f, f + '.1', f + '.spread'], 3);
  }
  return norm(sub(tipPos(sd, f), tipPos(sd, 'thumb'))) - gap;
}
// 엄지 자리 잡기: 끝을 goal에 가깝게, 다른 손가락은 파고들지 않게 (파고듦 0.2까지는 맞닿음으로 봄). 엄지 값만 조금씩 바꿔 봄.
function settleThumb(sd, goal) {
  const P = ['thumb.lift', 'thumb.cross', 'thumb.opp', 'thumb', 'thumb.2', 'thumb.3'].filter(k => hasV(sd, k));
  const cost = () => { const d = sub(tipPos(sd, 'thumb'), goal), o = Math.max(0, thumbOverlap(sd)[0] - 0.2); return dot(d, d) + 0.05 * o * o; };
  let c0 = cost();
  for (const st of [6, 3, 1.5]) for (let sw = 0; sw < 6; sw++) { let better = false;
    for (const k of P) for (const sg of [1, -1]) { const v = getV(sd, k); setV(sd, k, v + sg * st); const c1 = cost(); if (c1 < c0 - 1e-7) { c0 = c1; better = true; } else setV(sd, k, v); }
    if (!better) break; }
}
// 엄지 세 마디와 네 손가락 사이 파고듦 벌점 (굵기 합의 15%까지는 맞닿음으로 봄)
function thumbPen(sd) { const G = fingerSegs(sd); let p = 0; if (!G['1']) return 0;
  for (const A of G['1']) for (const f of ['2', '3', '4', '5']) for (const B of (G[f] || [])) { const rr = A.r + B.r, o = (rr - segDist(A.a, A.b, B.a, B.b)) / rr; p += Math.max(0, o - 0.15) ** 2; }
  return p; }
// 엄지 끝을 goal에 가깝게, 손가락을 파고들지 않게: 엄지 뿌리 세 축·굽힘·마디 몫(과 fingers면 손가락 굽힘)을 조금씩 바꿔 봄.
// 손가락은 처음 값보다 조금 덜 굽어도 되고(엄지를 덮음), 손끝은 손바닥을 뚫지 않게.
function fitThumb(sd, goal, fingers, goal2) {   // goal2: 엄지 끝마디 뿌리(끝 관절)가 갈 자리 (주면 엄지가 그 두 점을 잇는 방향으로 누움)
  const FG = fingers ? ['index', 'middle', 'ring', 'little'] : [], F0 = {}; for (const f of FG) F0[f] = getV(sd, f);
  const P = ['thumb.lift', 'thumb.cross', 'thumb.opp', 'thumb', 'thumb.2', 'thumb.3', ...FG].filter(k => hasV(sd, k));
  const cost = () => { const d = sub(tipPos(sd, 'thumb'), goal); let c = 40 * thumbPen(sd) + 2 * dot(d, d);
    if (goal2) { const g1 = fingerSegs(sd)['1'], d2 = g1 && g1[2] ? sub(g1[2].a, goal2) : [0, 0, 0]; c += dot(d2, d2); }
    for (const f of FG) c += 4e-4 * (F0[f] - 4 - getV(sd, f)) ** 2 + 0.5 * Math.max(0, (palmDepth(sd, f) ?? -99) - PALM_TIP) ** 2; return c; };
  let c0 = cost();
  for (const st of [8, 4, 2, 1]) for (let sw = 0; sw < 10; sw++) { let better = false;
    for (const k of P) for (const sg of [1, -1]) { const v = getV(sd, k); setV(sd, k, v + sg * st); const c1 = cost(); if (c1 < c0 - 1e-7) { c0 = c1; better = true; } else setV(sd, k, v); }
    if (!better) break; }
}
// 주먹의 엄지: 밖 = 굽힌 두 손가락(기본 검지·중지) 가운데 마디 앞면에 얹음, 안 = 엄지 끝을 약지 너클과 약지 끝 사이(주먹 안 빈 곳)로 넣고 손가락이 덮음
function thumbOut(sd, f = 'index', g = 'middle') { S = solve(pose); const G = fingerSegs(sd), A = G[FNUM[f]], B = G[FNUM[g]], w = S.P[IDX['wrist.' + sd]]; if (!A || !B || !G['1'] || !G['2'] || !G['5']) return;
  // 주먹 겉면(손바닥 반대쪽) 방향: 손등 법선의 반대. 엄지 끝은 둘째 손가락 가운데 마디 위, 끝 관절은 첫째 손가락 가운데 마디 위에 얹음 (엄지가 두 손가락을 가로질러 굽음)
  const n = mul(unit(cross(sub(G['2'][0].a, w), sub(G['5'][0].a, w))), sd === 'left' ? -1 : 1), mid = x => mul(add(x[1].a, x[1].b), 0.5);
  fitThumb(sd, add(mid(B), mul(n, THUMB_SIT * (B[1].r + G['1'][2].r))), false, add(mid(A), mul(n, THUMB_SIT * (A[1].r + G['1'][1].r)))); }
const THUMB_SIT = 0.9;   // 엄지가 손가락 위에 얹히는 높이 (두 굵기 합의 몫. 1보다 작으면 살짝 눌림)
function thumbIn(sd) { S = solve(pose); const G = fingerSegs(sd); if (!G['4']) return; fitThumb(sd, mul(add(G['4'][0].a, G['4'][2].b), 0.5), true); }
// 손 모양 틀 (값은 왼·오른 같음). fn이 있으면 값을 넣은 뒤 그 함수로 마무리 (맞대기 등)
const FISTV = {index: 92, middle: 92, ring: 92, little: 92, 'index.3': 15, 'middle.3': 15, 'ring.3': 15, 'little.3': 15};
const T_OUT = {thumb: 35, 'thumb.lift': 10, 'thumb.cross': 30, 'thumb.opp': 25, 'thumb.2': 15, 'thumb.3': 30};   // 주먹 위로 접은 엄지 (검지·중지 가운데 마디 위)
const T_IN = {thumb: 30, 'thumb.lift': -5, 'thumb.cross': 45, 'thumb.opp': 15};                      // 손바닥 안으로 접은 엄지 (손가락 밑, 시작값: thumbIn이 다듬음)
const HANDS = [
  ['휴식', null],
  ['편 손', {thumb: 0, index: 0, middle: 0, ring: 0, little: 0, spread: 0}],
  ['주먹 (엄지 밖)', {...FISTV, ...T_OUT}, sd => thumbOut(sd)],
  ['주먹 (엄지 안)', {...FISTV, ...T_IN}, sd => thumbIn(sd)],
  ['가리키기', {...FISTV, index: 0, 'index.3': 0, ...T_OUT}, sd => thumbOut(sd, 'middle', 'ring')],
  ['브이', {...FISTV, index: 0, middle: 0, 'index.3': 0, 'middle.3': 0, 'index.spread': 8, 'middle.spread': -8, ...T_OUT, 'thumb.cross': 40}, sd => thumbOut(sd, 'ring', 'little')],
  ['OK', {thumb: 20, index: 40, middle: 8, ring: 12, little: 16, spread: 10, 'thumb.lift': 25, 'thumb.opp': 40, 'thumb.cross': 10}, sd => { touchTips(sd, 'index'); settleThumb(sd, tipPos(sd, 'thumb')); }],
  ['엄지 척', {...FISTV, thumb: 0, 'thumb.lift': 5, 'thumb.cross': -15, 'thumb.opp': 0}],
  ['행운 (꼬기)', {...FISTV, index: 5, middle: 5, 'index.3': 0, 'middle.3': 0, 'index.1': 22, 'middle.1': -18, 'index.spread': -10, 'middle.spread': 20, ...T_OUT, 'thumb.cross': 40}, sd => thumbOut(sd, 'ring', 'little')],
  ['뿔', {...FISTV, index: 0, little: 0, 'index.3': 0, 'little.3': 0, 'index.spread': 5, 'little.spread': 8, ...T_OUT, 'thumb.cross': 40}, sd => thumbOut(sd, 'middle', 'ring')],
  ['전화', {...FISTV, little: 0, 'little.3': 0, 'little.spread': 15, thumb: 0, 'thumb.lift': 20, 'thumb.cross': -15, 'thumb.opp': 5}],
  ['잡기', {thumb: 30, index: 60, middle: 65, ring: 70, little: 75, 'thumb.lift': 30, 'thumb.opp': 30}, sd => settleThumb(sd, tipPos(sd, 'thumb'))],
];
function snapThumb(sd) {   // 엄지 끝을 다른 손가락 끝 가까이(두 끝 굵기 합의 2.5배 안) 놓으면 맞닿게
  const a = tipPos(sd, 'thumb'), R = fingerRadii(), S2 = sd === 'left' ? 'L' : 'R'; let best = null, bd = Infinity;
  for (const f of ['index', 'middle', 'ring', 'little']) { const b = tipPos(sd, f), lim = 2.5 * ((R['finger1-3.' + S2] || 0.03) + (R['finger' + FNUM[f] + '-3.' + S2] || 0.03)), d = norm(sub(a, b)); if (d < lim && d < bd) { bd = d; best = f; } }
  if (best) { touchTips(sd, best); setMsg('엄지와 ' + {index: '검지', middle: '중지', ring: '약지', little: '소지'}[best] + ' 끝을 맞댔습니다'); }
}
function applyHand(sd, k) {
  const h = HANDS[k]; clearHand(sd); if (!h[1]) return;
  for (const [key, v] of Object.entries(h[1])) if (hasV(sd, key)) setV(sd, key, v);
  for (const f of ['index', 'middle', 'ring', 'little', 'thumb']) if (hasV(sd, f) && (pose.values || {})[hk(sd, f)] === undefined) setV(sd, f, restV(sd, f));
  const fist = ['index', 'middle', 'ring', 'little'].filter(f => hasV(sd, f) && getV(sd, f) >= 80);
  for (const f of fist) fitCurl(sd, f);   // 주먹으로 접은 손가락: 손끝이 손바닥 겉면에 닿게 (표 값 92는 손등을 뚫음)
  if (!Object.keys(h[1]).some(k => /spread/.test(k))) fitSpread(sd, fist);   // 벌림을 따로 정하지 않은 틀: 접은 손가락끼리 붙임
  if (h[2]) h[2](sd);
}
function clampTw(n, v) {   // 비틀림 범위가 있는 관절은 고리로 범위 밖까지 못 돌림 (몸 기준 값 = 값 × 왼 1·오른 -1)
  const L = limOf(n, 'twist'); if (!L || !n.startsWith('elbow')) return v; const s = n.endsWith('.right') ? -1 : 1;
  return s * Math.max(L[0], Math.min(L[1], s * v));
}
function applyRot(n, dR) {
  const i = IDX[n], p = S.P[i], k = CURVE.indexOf(n), ik = ikOf(n);
  if (k >= 0) {
    const a = unit(sub(S.P[IDX[CURVE[k + 1]]], p)), [sw, tw] = decompose(dR, a), pts = pose.curves[0].points;
    for (let q = k + 1; q < pts.length; q++) pts[q] = rotAbout(pts[q], p, sw);
    rot(n).twist = (rot(n).twist || 0) + tw;
    if (k <= 2) carry(k === 0 ? Object.keys(CH) : ['arm.left', 'arm.right'], p, dR);
  } else if (ik && ik[1] === 0) {
    const sp = pose.ik[ik[0]], a = unit(sub(S.P[CH[ik[0]][1]], p)), [, tw] = decompose(dR, a);
    sp.target = rotAbout(sp.target, p, dR); sp.pole = mv(dR, sp.pole); if (!sp.hinge) rot(n).twist = (rot(n).twist || 0) + tw;   // 경첩이면 위팔 돌림은 손·팔꿈치를 함께 돌리는 것으로 끝
  } else if (ik && ik[1] === 1) {
    const sp = pose.ik[ik[0]], a = unit(sub(S.P[CH[ik[0]][2]], p)), [sw, tw] = decompose(dR, a);
    sp.target = rotAbout(sp.target, p, sw); sp.pole = sub(p, S.P[CH[ik[0]][0]]); rot(n).twist = clampTw(n, (rot(n).twist || 0) + tw);
  } else if (n.startsWith('wrist.')) {   // 손 돌리기: 아래팔 축 둘레 몫은 아래팔(팔꿈치 비틀림)로, 나머지만 손목 굽힘·기울기로
    const el = 'elbow.' + n.split('.')[1], a = unit(sub(p, S.P[IDX[el]])), [sw, tw] = decompose(dR, a);
    rot(el).twist = clampTw(el, (rot(el).twist || 0) + tw); S = solve(pose);
    const L = mm(tr(S.W[PAR[i]]), mm(sw, S.W[i])), g = localAngles(L, FR[i]); pose.rotations[n] = {flex: g.flex, abduct: g.abduct, twist: 0};
  } else {
    const L = mm(tr(S.W[PAR[i]]), mm(dR, S.W[i])), g = localAngles(L, FR[i]); pose.rotations[n] = {flex: g.flex, abduct: g.abduct, twist: g.twist};
  }
  S = solve(pose);
  if (n.startsWith('shoulder.')) clavFollow(n.split('.')[1]);
}
let prevQ = null;
gizmo.addEventListener('mouseDown', () => { push(); prevQ = proxy.quaternion.clone(); });
gizmo.addEventListener('objectChange', () => {
  if (!sel || !prevQ) return; const q = proxy.quaternion.clone(), d = q.clone().multiply(prevQ.clone().invert()); prevQ = q;
  const ang = 2 * Math.acos(Math.max(-1, Math.min(1, Math.abs(d.w)))) * R2D, sx = Math.sqrt(Math.max(1e-12, 1 - d.w * d.w)) * (d.w < 0 ? -1 : 1), ax = [d.x / sx, d.y / sx, d.z / sx];
  if (ang < 1e-4) return; const n = sel;
  limited(t => applyRot(n, axisAngle(ax, ang * t))); update();   // 범위 끝에서 멈춤
});
gizmo.addEventListener('mouseUp', () => { prevQ = null; refreshSliders(); syncProxy(); });
// ---------- 뻗기 도움 ----------
let assistOn = true, used = {};
const reachOf = nm => { const ch = CH[nm]; return (norm(OFF[ch[1]]) + norm(OFF[ch[2]])) * 0.999; };
const excess = nm => norm(sub(pose.ik[nm].target, S.P[CH[nm][0]])) - reachOf(nm);
function turnToward(j, nm, deg) {   // 관절 j를 돌려 사슬 뿌리를 목표 쪽으로 (deg만큼)
  const c = S.P[IDX[j]], r = S.P[CH[nm][0]], t = pose.ik[nm].target, ax = cross(sub(r, c), sub(t, c));
  if (norm(ax) < 1e-9) return false; applyRot(j, axisAngle(ax, deg)); return true;
}
// 관절이 몸 기준 범위를 넘었는지 (뻗기 도움이 쇄골·견갑을 범위 밖으로 밀지 않게)
function outOfRange(n) {
  const [b, sd] = n.split('.'), L = LIM[b]; if (!L) return false;
  const a = measured(n), v = a.abduct * (sd === 'right' ? -1 : 1);
  return a.flex < L.flex[0] || a.flex > L.flex[1] || (L.abL && (v < L.abL[0] || v > L.abL[1]));
}
function assist(nm) {
  S = solve(pose); if (excess(nm) <= 0) return;
  const end = N[CH[nm][2]], had = locks.has(end); locks.add(end);          // 끄는 손·발은 몸이 돌아도 제자리
  const side = nm.split('.')[1];
  const steps = nm.startsWith('arm') ? [['clavicle.' + side, 25], ['chest', 20], ['waist', 15]] : [];
  for (const [j, lim] of steps) {
    while (excess(nm) > 1e-3 && (used[j] || 0) < lim) { const e = excess(nm), d = Math.min(1.5, lim - (used[j] || 0)), keep = clone(pose); if (!turnToward(j, nm, d)) break;
      if (excess(nm) >= e - 1e-6 || outOfRange(j)) { pose = keep; S = solve(pose); break; } used[j] = (used[j] || 0) + d; }
  }
  if (nm.startsWith('leg') && excess(nm) > 1e-3) {   // 다리: 골반이 목표 쪽으로 (0.6H까지)
    const r = S.P[CH[nm][0]], dir = unit(sub(pose.ik[nm].target, r)), amt = Math.min(excess(nm), 0.6 - (used.legMove || 0)); if (amt <= 0) { if (!had) locks.delete(end); return; } used.legMove = (used.legMove || 0) + amt; const mv0 = mul(dir, amt);
    pose.curves[0].points = pose.curves[0].points.map(p => add(p, mv0));
    for (const k of Object.keys(CH)) if (k !== nm && !locks.has(N[CH[k][2]])) pose.ik[k].target = add(pose.ik[k].target, mv0);
    S = solve(pose);
  }
  if (!had) locks.delete(end);
}
// 쇄골 따라 올리기 (견갑상완 리듬): 위팔이 몸통 아래쪽에서 30°를 넘어 들리면 넘은 만큼의 1/5을 쇄골 굽힘으로 (최대 30°).
// 손·사람이 준 쇄골 값은 그대로 두고 자동 몫(autoC)만 바꾼다. 자세 파일에 값으로 남아 drawsmith가 같은 자리를 계산한다.
let clavOn = true, autoC = {};
const sgS = side => side === 'left' ? 1 : -1;
const torsoF = () => { const W = S.W[IDX['chest']]; return {fwd: unit(mv(W, [0, 0, 1])), up: unit(sub(S.P[IDX['neck']], S.P[IDX['chest']]))}; };
const elevOf = side => { const u = sub(S.P[IDX['elbow.' + side]], S.P[IDX['shoulder.' + side]]), d = sub(S.P[IDX['chest']], S.P[IDX['neck']]);
  return Math.acos(Math.max(-1, Math.min(1, dot(u, d) / (norm(u) * norm(d) || 1)))) * R2D; };
const rhythm = side => Math.max(0, Math.min(30, 0.2 * (elevOf(side) - 30)));
// 견갑 내밈·모음 (쇄골 abduct): 위팔이 몸 앞으로 나가면 견갑이 옆구리 쪽으로(내밈), 뒤로 가면 척추 쪽으로(모음).
// 위팔 방향의 앞 성분 × 18° (앞으로 곧게 = 내밈 18°), 뒤 성분 × 22° (뒤로 젖힘 = 모음). 쇄골 abduct 부호: 몸 기준 +가 모음.
// 팔이 내려져 있으면(손이 허벅지 앞 등) 견갑은 거의 안 움직이므로, 위팔이 들린 만큼(90°에서 전부) 곱한다.
const protractOf = side => { const u = unit(sub(S.P[IDX['elbow.' + side]], S.P[IDX['shoulder.' + side]])), f = dot(u, torsoF().fwd); return (f > 0 ? 18 : 22) * f * Math.min(1, elevOf(side) / 90); };
const autoAb = side => -protractOf(side) * sgS(side);
function clavInit() { autoC = {}; for (const side of ['left', 'right']) { const r = (pose.rotations || {})['clavicle.' + side] || {}, f = r.flex || 0, a = r.abduct || 0, aa = autoAb(side);
  autoC[side] = {flex: Math.max(0, Math.min(f, rhythm(side))), ab: Math.sign(a) === Math.sign(aa) ? Math.sign(a) * Math.min(Math.abs(a), Math.abs(aa)) : 0}; } }
function clavFollow(side) {
  if (!clavOn || !IDX['clavicle.' + side]) return;
  S = solve(pose); const A = autoC[side] = autoC[side] || {flex: 0, ab: 0};
  for (let it = 0; it < 3; it++) { const c = +rhythm(side).toFixed(2), b = +autoAb(side).toFixed(2), r = rot('clavicle.' + side);
    if (Math.abs(c - A.flex) < 0.01 && Math.abs(b - A.ab) < 0.01) break;
    r.flex = +((r.flex || 0) - A.flex + c).toFixed(2); r.abduct = +((r.abduct || 0) - A.ab + b).toFixed(2); A.flex = c; A.ab = b; S = solve(pose); }
}
// 견봉 공: 끌면 앞뒤 = 내밈·모음, 위아래 = 올림·내림 (팔 따라 붙는 자동 몫 위에 더함). 손이 안 잠겼으면 손도 어깨와 같이 옮김.
const CLAV_L = 0.68;
const acroPos = side => add(S.P[IDX['shoulder.' + side]], mul(torsoF().up, 0.18));
function dragAcro(side, dw) {
  const {fwd, up} = torsoF(), sh0 = S.P[IDX['shoulder.' + side]].slice(), r = rot('clavicle.' + side);
  r.flex = +((r.flex || 0) + dot(dw, up) / CLAV_L * R2D).toFixed(2);
  r.abduct = +((r.abduct || 0) - sgS(side) * dot(dw, fwd) / CLAV_L * R2D).toFixed(2);
  S = solve(pose); const d = sub(S.P[IDX['shoulder.' + side]], sh0), nm = 'arm.' + side;
  if (pose.ik[nm] && !locks.has('wrist.' + side)) pose.ik[nm].target = add(pose.ik[nm].target, d);
}
// 목 공: 머리 밑(위 목)을 끌어 머리를 앞으로 내밀기·뒤로 당기기·들기. 아래 목(목 관절)이 그쪽으로 돌고,
// 위 목(머리 관절)이 반대로 돌아 머리 방향은 그대로 (거북목 = 아래 목 숙임 + 위 목 젖힘). 목 길이는 그대로라 위로는 목이 곧게 서는 데까지.
function dragNape(dw) {
  const pn = S.P[IDX['neck']], ph = S.P[IDX['head']], d0 = unit(sub(ph, pn)), d1 = unit(sub(add(ph, dw), pn));
  if (norm(sub(d1, d0)) < 1e-9) return;
  const R = rotBetween(d0, d1, [1, 0, 0]); applyRot('neck', R); applyRot('head', tr(R));
}
const endName = nm => (nm.endsWith('left') ? '왼' : '오른') + (nm.startsWith('arm') ? '손' : '발');
function snapTarget(nm) {   // 닿지 않으면 손잡이를 손·발 자리로 되돌림
  S = solve(pose); if (excess(nm) > 0) pose.ik[nm].target = S.P[CH[nm][2]].slice();
}
const LOCKN = [['wrist.left', '왼손'], ['wrist.right', '오른손'], ['ankle.left', '왼발'], ['ankle.right', '오른발']];
function drawLocks() {
  $('locks').innerHTML = LOCKN.map(([n, l]) => `<button data-n="${n}" class="${locks.has(n) ? 'on' : ''}" aria-pressed="${locks.has(n)}">${locks.has(n) ? '🔒' : '🔓'} ${l}</button>`).join('');
  $('locks').querySelectorAll('button').forEach(b => b.onclick = () => { const n = b.dataset.n; locks.has(n) ? locks.delete(n) : locks.add(n); drawLocks(); if (sel) select(sel); });
}
drawLocks();
$('assist').onchange = e => { assistOn = e.target.checked; };
$('clav').onchange = e => { clavOn = e.target.checked; clavInit(); };
// ---------- 끌기·누르기 ----------
const ray = new THREE.Raycaster();
let drag = null, down = null;
const ndc = e => { const r = cvs.getBoundingClientRect(); return {x: e.clientX - r.left, y: e.clientY - r.top, v: new THREE.Vector2((e.clientX - r.left) / r.width * 2 - 1, -(e.clientY - r.top) / r.height * 2 + 1)}; };
const toScreen = p => { const v = new THREE.Vector3(...p).project(cam); return [(v.x + 1) / 2 * cvs.clientWidth, (1 - v.y) / 2 * cvs.clientHeight, v.z]; };
const pts = new Set(); let down0 = null;
cvs.addEventListener('pointerdown', e => {
  pts.add(e.pointerId); const q = ndc(e); ptr = {x: q.x, y: q.y}; need = true;
  if (pts.size > 1) { if (drag) { drag = null; orbit.enabled = true; } down = null; return; }
  for (const s of insets) { const r = s.rect; if (r && q.x >= r.x && q.x <= r.x + r.w && q.y >= r.y && q.y <= r.y + r.h) { setYaw(s === insets[0] ? 90 : 0); e.stopImmediatePropagation(); return; } }
  if (showH && !gizmo.axis) {
    let best = null, bd = e.pointerType === 'mouse' ? 18 : 30;
    for (const h of handles) { if (h.kind === 'tip' && sel !== 'wrist.' + h.nm.split('.')[0]) continue; const s = toScreen(handlePos(h)), d = Math.hypot(s[0] - q.x, s[1] - q.y), lim = h.kind === 'tip' ? bd * 0.6 : bd; if (s[2] < 1 && d < lim) { bd = d; best = h; } }
    if (best && best.kind === 'spine') { hidden = false; select(best.nm); e.stopImmediatePropagation(); return; }
    if (best) {
      push(); const p0 = new THREE.Vector3(...handlePos(best)), n = new THREE.Vector3(); cam.getWorldDirection(n);
      down0 = {x: q.x, y: q.y}; drag = {h: best, plane: new THREE.Plane().setFromNormalAndCoplanarPoint(n, p0), last: p0}; used = {legMove: 0};
      orbit.enabled = false; cvs.setPointerCapture(e.pointerId); e.stopImmediatePropagation(); return;
    }
  }
  down = {x: q.x, y: q.y, t: performance.now()};
}, true);
cvs.addEventListener('pointermove', e => {
  { const q0 = ndc(e); ptr = {x: q0.x, y: q0.y}; if (hidden) need = true; }
  if (!drag) return; const q = ndc(e); ray.setFromCamera(q.v, cam); const hit = new THREE.Vector3();
  if (!ray.ray.intersectPlane(drag.plane, hit)) return;
  const dw0 = [hit.x - drag.last.x, hit.y - drag.last.y, hit.z - drag.last.z]; drag.last = hit; const h = drag.h;
  const tDone = limited(t => { const dw = mul(dw0, t);
  if (h.kind === 'target') { pose.ik[h.nm].target = add(pose.ik[h.nm].target, dw); if (h.nm.startsWith('arm')) clavFollow(h.nm.split('.')[1]); if (assistOn) assist(h.nm); }
  else if (h.kind === 'pole') { pose.ik[h.nm].pole = sub(add(S.P[CH[h.nm][1]], dw), S.P[CH[h.nm][0]]); if (h.nm.startsWith('arm')) clavFollow(h.nm.split('.')[1]); }
  else if (h.kind === 'acro') dragAcro(h.nm, dw);
  else if (h.kind === 'nape') dragNape(dw);
  else if (h.kind === 'tip') { const [sd, f] = h.nm.split('.'); dragTip(sd, f, dw); }
  else { pose.curves[0].points = pose.curves[0].points.map(p => add(p, dw)); for (const nm of Object.keys(CH)) if (!locks.has(N[CH[nm][2]])) pose.ik[nm].target = add(pose.ik[nm].target, dw); }
  }, h.kind === 'target' && h.nm.startsWith('arm') ? new RegExp('^shoulder\\.' + h.nm.split('.')[1] + ' twist$') : null);
  if (h.kind === 'target') { tetherNm = h.nm; if (tDone < 0.999 && lastBlock) setMsg(`${endName(h.nm)}이 더 못 갑니다: ${blockLabel(lastBlock)}에서 막힘`); }
  S = solve(pose); update(); if (sel) syncProxy();
});
const up = e => {
  pts.delete(e.pointerId);
  if (drag) { tetherNm = null; for (const nm of Object.keys(CH)) if (pose.ik[nm] && !locks.has(N[CH[nm][2]])) snapTarget(nm); if (drag.h.kind === 'tip' && drag.h.nm.endsWith('.thumb')) snapThumb(drag.h.nm.split('.')[0]); if ((drag.h.kind === 'pelvis' || drag.h.kind === 'nape') && down0 && Math.hypot(ndc(e).x - down0.x, ndc(e).y - down0.y) < 5) select(drag.h.kind === 'pelvis' ? 'pelvis' : 'neck'); drag = null; orbit.enabled = true; S = solve(pose); update(); refreshSliders(); return; }   // 놓으면 못 닿은 공은 실제 손·발 자리로 (잠긴 손·발은 그대로)
  if (down && !gizmo.dragging) { const q = ndc(e);
    if (Math.hypot(q.x - down.x, q.y - down.y) < 7 && performance.now() - down.t < 600 && body && body.visible) {
      ray.setFromCamera(q.v, cam); const hit = ray.intersectObjects(headMesh ? [body, headMesh] : [body])[0];
      if (hit) { const f = hit.face, cand = [f.a, f.b, f.c].map(v => MESH.PJ[hit.object === headMesh ? HEAD.I[3*v] : v]); hidden = false; select(N[cand[0]]); } else { hidden = true; select(null); need = true; }
    } }
  down = null;
};
cvs.addEventListener('pointerup', up); cvs.addEventListener('pointercancel', up);
// ---------- 미세 조정 ----------
function measured(n) { const i = IDX[n]; return localAngles(PAR[i] < 0 ? S.W[i] : mm(tr(S.W[PAR[i]]), S.W[i]), FR[i]); }   // 골반(뿌리)은 세계 기준
// 범위 넘음 (몸 기준, 관절·축마다). 조작이 어느 하나라도 더 넘게 하면 그러지 않는 데까지만 움직임 (예전 자세가 이미 넘었어도 더 넘지 않게).
function overs() { const o = {}; for (const b of Object.keys(LIM)) for (const nm of namesOf(b)) { if (IDX[nm] === undefined) continue;
  if (b === 'shoulder') { const r = shoulderROM(nm); o[nm + ' flex'] = r.over; o[nm + ' abduct'] = 0; o[nm + ' twist'] = r.twOver; continue; }   // 어깨는 방향·비틀림으로 (checks.js shoulderROM)
  const m = measured(nm);
  for (const a of ['flex', 'abduct', 'twist']) { const L = limOf(nm, a); if (!L) continue; const x = (a === 'flex' ? 1 : sgn(nm)) * m[a]; o[nm + ' ' + a] = Math.max(0, L[0] - x, x - L[1]); } }
  o['neckhead twist'] = Math.max(0, Math.abs(neckTwist()) - NECK_TW); return o; }   // 목과 머리를 합친 비틀림
const worse = (o0, o1, skip) => Object.keys(o1).some(k => !(skip && skip.test(k)) && o1[k] > (o0[k] || 0) + 0.05);
const snap = () => ({p: clone(pose), u: JSON.stringify(used), a: JSON.stringify(autoC)});   // 조작 전 상태 (견갑 자동 몫 autoC 포함: 빼면 되돌린 뒤 견갑이 어긋남)
const restore = k => { pose = clone(k.p); used = JSON.parse(k.u); autoC = JSON.parse(k.a); S = solve(pose); };
// skip: 이 조작이 다루지 않는 축은 막지 않음 (손 공 끌기는 위팔 비틀림을 팔꿈치 공이 정하므로, 머리 위를 지나며 비틀림이 뒤집혀도 멈추지 않음. 비틀림은 검사 목록에 남음)
let lastBlock = null;   // 마지막으로 조작을 막은 관절 축 ('shoulder.left flex' 등)
function limited(step, skip) {   // step(t): 지금 자세에서 조작의 t 몫을 적용. 더 넘지 않는 가장 큰 t (8번 반으로 나눠 찾음)
  const o0 = overs(), k0 = snap();
  step(1); S = solve(pose); const o1 = overs(); if (!worse(o0, o1, skip)) return 1;
  lastBlock = Object.keys(o1).filter(k => !(skip && skip.test(k))).sort((a, b) => (o1[b] - (o0[b] || 0)) - (o1[a] - (o0[a] || 0)))[0];
  let lo = 0, hi = 1;
  for (let k = 0; k < 8; k++) { const t = (lo + hi) / 2; restore(k0); step(t); S = solve(pose); if (!worse(o0, overs(), skip)) lo = t; else hi = t; }
  restore(k0); if (lo > 0) { step(lo); S = solve(pose); }
  return lo;
}
// 척추·골반 칸: 값 = 지금 각도(몸 기준). 칸을 바꾸면 그 축(빨강 굽힘 x·파랑 벌림 z·초록 비틀림 y) 둘레로 차이만큼 돌림.
const AXCOL = {flex: 0, twist: 1, abduct: 2}, axSign = {};
function turnAxis(n, a, deg) { const i = IDX[n], F = mm(S.W[i], FR[i]); applyRot(n, axisAngle([F[0][AXCOL[a]], F[1][AXCOL[a]], F[2][AXCOL[a]]], deg)); }
function setSpine(n, a, v) {
  for (let it = 0; it < 3; it++) {
    const cur = measured(n)[a], d = v - cur; if (Math.abs(d) < 0.05) break;
    const key = n + a; if (!axSign[key]) { const keep = clone(pose); turnAxis(n, a, 1); const moved = measured(n)[a] - cur; pose = keep; S = solve(pose); axSign[key] = moved >= 0 ? 1 : -1; }
    turnAxis(n, a, axSign[key] * d);
  }
}
function limOf(n, ax) {   // 이 관절·축의 범위 [lo, hi] (몸 기준), 없으면 null
  const [b, s] = n.split('.'), L = LIM[b]; if (!L) return null;
  if (ax === 'flex') return L.flex; if (ax === 'abduct') return L.abL || (L.hinge ? [-L.hinge, L.hinge] : null); if (ax === 'twist') return L.twL || null; return null;
}
const sgn = n => n.endsWith('.right') ? -1 : 1;
function blockLabel(key) {   // 막은 축을 사람 말로: 어깨는 들림 범위, 나머지는 관절·축 범위
  if (key === 'neckhead twist') return `목·머리를 합친 비틀림 한도(${NECK_TW}°)`;
  const [n, a] = key.split(' '); if (n.startsWith('shoulder.')) { const r = shoulderROM(n); return a === 'twist' ? `${jname(n)} 비틀림 범위(${limOf(n, 'twist').join('~')}°)` : `${jname(n)} 들림 범위(${Math.min(r.L, 180).toFixed(0)}°)`; }
  const L = limOf(n, a); return `${jname(n)} ${AXK[a]} 범위` + (L ? `(${L[0]}~${L[1]}°)` : ''); }
function refreshSliders() {
  faceSliders();
  const n = sel, box = $('sliders'); if (!n) { box.innerHTML = ''; return; }
  const sp = SPJ.includes(n), ax = sp ? ['flex', 'abduct', 'twist'] : FREE[n.split('.')[0]] || ['twist'], m = measured(n), g = sp ? m : rot(n);
  let h = ax.map(a => `<label class="sl">${axLabel(n, a)}<input type="range" id="s_${a}" min="-180" max="180" step="1" value="${Math.round(g[a] || 0)}"><input type="number" class="num" id="o_${a}" step="1" value="${Math.round(g[a] || 0)}" aria-label="${axLabel(n, a)} 값"></label>`).join('');
  if (n === 'pelvis') h += '<p class="hint">골반 각도는 바닥 기준입니다. 파란 공을 끌면 골반이 옮겨지고, 잠긴 발은 제자리라 다리가 맞춰 굽습니다.</p>';
  const shR = n.startsWith('shoulder.') ? shoulderROM(n) : null;   // 어깨: 들림(이 방향의 끝까지)·비틀림
  h += '<div class="meas"><b>지금 각도 (몸 기준)</b>' + (shR ? ['lift', 'twist'] : ['flex', 'abduct', 'twist']).map(a => {
    const v = shR ? (a === 'lift' ? shR.e : shR.twist) : (a === 'flex' ? 1 : sgn(n)) * m[a], L = limOf(n, shR ? 'twist' : a);
    if (shR && a === 'lift') { const lo = -10, hi = 190, X = x => ((x - lo) / (hi - lo) * 100).toFixed(1) + '%', out = shR.over > 4;
      return `<div class="mr${out ? ' bad' : ''}"><span>들림</span><span class="bar" title="이 방향 범위 0° ~ ${Math.min(shR.L, 180).toFixed(0)}° (머리 위 ${shR.cap.toFixed(0)}°부터도 됨)"><i style="left:${X(0)};width:calc(${X(Math.min(shR.L, 180))} - ${X(0)})"></i>${shR.L < shR.cap ? `<i style="left:${X(shR.cap)};width:calc(${X(180)} - ${X(shR.cap)})"></i>` : ''}<b style="left:${X(v)}"></b></span><span>${v.toFixed(0)}°</span></div>`; }
    if (!L) return `<div class="mr"><span>${axLabel(n, a)}</span><span class="bar none"></span><span>${v.toFixed(0)}°</span></div>`;
    const lo = Math.min(L[0], v) - 10, hi = Math.max(L[1], v) + 10, X = x => ((x - lo) / (hi - lo) * 100).toFixed(1) + '%', out = v < L[0] - 4 || v > L[1] + 4;
    return `<div class="mr${out ? ' bad' : ''}"><span>${axLabel(n, a)}</span><span class="bar" title="범위 ${L[0]}° ~ ${L[1]}°"><i style="left:${X(L[0])};width:calc(${X(L[1])} - ${X(L[0])})"></i><b style="left:${X(v)}"></b></span><span>${v.toFixed(0)}°</span></div>`;
  }).join('') + '<p class="hint">막대의 밝은 칸 = 관절 범위, 점 = 지금 값.</p></div>';
  if (n.startsWith('wrist.')) {   // 손: 자세 values의 hand.<쪽>.* (checks.js HR 표). 값이 없으면 휴식 손.
    const sd = n.split('.')[1], gv = Math.round(gripOf(sd));
    const row = (key, label) => { if (key !== 'grip' && !hasV(sd, key)) return ''; const r = key === 'grip' ? [0, 100] : handRange(key), v = Math.round(key === 'grip' ? gv : getV(sd, key)), id = key.replace(/\./g, '_');
      return `<label class="sl">${label}<input type="range" id="s_h_${id}" data-k="${key}" min="${r[0]}" max="${r[1]}" step="1" value="${v}"><input type="number" class="num" id="o_h_${id}" min="${r[0]}" max="${r[1]}" step="1" value="${v}" aria-label="${label} 값"></label>`; };
    const FG = [['index', '검지'], ['middle', '중지'], ['ring', '약지'], ['little', '소지']];
    h += '<div class="fingers"><b>손 모양</b><div class="hp">' + HANDS.map(([t], k) => `<button class="gp" data-k="${k}">${t}</button>`).join('') + '</div>' +
      row('grip', '쥐기') + row('spread', '벌림') +
      `<details open><summary>엄지</summary>${row('thumb', '굽힘')}${row('thumb.lift', '들기 (손바닥 앞으로)')}${row('thumb.cross', '가로지르기 (새끼 쪽)')}${row('thumb.opp', '맞섬 (바닥이 손가락 쪽)')}${row('thumb.2', '가운데 마디')}${row('thumb.3', '끝 마디')}` +
      `<div class="row">${FG.map(([f, t]) => `<button class="touch" data-f="${f}">엄지↔${t} 맞대기</button>`).join('')}</div></details>` +
      FG.map(([f, t]) => `<details><summary>${t}</summary>${row(f, '굽힘 (묶음)')}${row(f + '.1', '뿌리 마디 +')}${row(f + '.2', '가운데 마디 +')}${row(f + '.3', '끝 마디 +')}${row(f + '.spread', '벌림 (− 모음·꼬기)')}</details>`).join('') +
      '<p class="hint">보라 공(손가락 끝)을 끌면 그 손가락이 따라옵니다. 엄지 끝 공을 다른 손가락 끝 가까이 놓으면 맞닿습니다. 벌림을 줄이면 이웃 손가락에 닿는 데서 멈춥니다(앞뒤로 비켜 지나가면 꼬기).</p></div>';
  }
  if (n.startsWith('ankle.')) {   // 발가락: 자세 values의 foot.<쪽>.toes (+ 굽힘, − 젖힘). 몸 메시 bend가 이 값을 읽음
    const tk = 'foot.' + n.split('.')[1] + '.toes', own = (pose.values || {})[tk] !== undefined, v = Math.round(own ? pose.values[tk] : AUTO[tk] || 0);
    h += `<div class="toes"><b>발가락${own ? '' : ' (저절로)'}</b> <button id="b_toe_auto"${own ? '' : ' disabled'}>저절로</button><label class="sl">굽힘 (− 젖힘)<input type="range" id="s_toe" min="-${TOE_BACK}" max="45" step="1" value="${v}"><input type="number" class="num" id="o_toe" min="-${TOE_BACK}" max="45" step="1" value="${v}" aria-label="발가락 굽힘 값"></label>` +
      '<p class="hint">값을 정하지 않으면 발끝이 바닥에 닿을 때 발가락이 저절로 젖혀져 바닥에 붙습니다. 직접 정하면 그 값을 따르고, 「저절로」로 되돌립니다.</p></div>';
  }
  box.innerHTML = h;
  if (n.startsWith('wrist.')) {
    const sd = n.split('.')[1];
    const refreshHand = () => { for (const el of box.querySelectorAll('input[type=range][data-k]')) { const k = el.dataset.k, v = Math.round(k === 'grip' ? gripOf(sd) : getV(sd, k)); el.value = v; el.nextElementSibling.value = v; } };
    const setKey = (k, v) => {
      if (k === 'grip') { setGrip(sd, v); return; }
      if (!/spread/.test(k)) { setV(sd, k, v); return; }
      const v0 = getV(sd, k), o0 = Math.max(0.05, fingerOverlap(sd)[0]); setV(sd, k, v);   // 벌림: 이웃 손가락을 더 파고들면 닿는 데까지만
      if (fingerOverlap(sd)[0] <= o0 + 1e-3) return; let lo = 0, hi = 1;
      for (let it = 0; it < 7; it++) { const t = (lo + hi) / 2; setV(sd, k, v0 + t * (v - v0)); if (fingerOverlap(sd)[0] <= o0 + 1e-3) lo = t; else hi = t; }
      setV(sd, k, v0 + lo * (v - v0));
    };
    for (const sl of box.querySelectorAll('input[type=range][data-k]')) { const nu = sl.nextElementSibling, k = sl.dataset.k;
      const set = v => { setKey(k, v || 0); S = solve(pose); update(); refreshHand(); };
      sl.addEventListener('pointerdown', push); sl.addEventListener('input', () => set(+sl.value)); nu.addEventListener('focus', push); nu.addEventListener('change', () => set(+nu.value)); }
    for (const el of box.querySelectorAll('button.gp')) el.onclick = () => { push(); applyHand(sd, +el.dataset.k); S = solve(pose); update(); refreshHand(); };
    for (const el of box.querySelectorAll('button.touch')) el.onclick = () => { push(); touchTips(sd, el.dataset.f); S = solve(pose); update(); refreshHand(); };
  }


  if (n.startsWith('ankle.')) {
    const k = 'foot.' + n.split('.')[1] + '.toes', el = $('s_toe'), nb = $('o_toe');
    const set = v => { v = Math.max(-TOE_BACK, Math.min(45, v || 0)); pose.values = pose.values || {}; pose.values[k] = v; el.value = v; nb.value = v; update(); };
    $('b_toe_auto').onclick = () => { push(); if (pose.values) delete pose.values[k]; update(); refreshSliders(); };
    el.addEventListener('pointerdown', push); el.addEventListener('input', () => set(+el.value)); nb.addEventListener('focus', push); nb.addEventListener('change', () => set(+nb.value));
  }
  for (const a of ax) { const el = $('s_' + a), nb = $('o_' + a);
    const set = v => { if (locks.has(n) && !/^(ankle|wrist)/.test(n)) return; const cur = SPJ.includes(n) ? measured(n)[a] : (rot(n)[a] || 0); limited(t => { if (SPJ.includes(n)) setSpine(n, a, cur + t * (v - cur)); else rot(n)[a] = cur + t * (v - cur); }); S = solve(pose); update(); syncProxy(); };
    el.addEventListener('pointerdown', push); el.addEventListener('keydown', push);
    el.addEventListener('input', () => { nb.value = el.value; set(+el.value); });
    el.addEventListener('change', refreshSliders);
    nb.addEventListener('focus', push);
    nb.addEventListener('change', () => { const v = Math.max(-180, Math.min(180, +nb.value || 0)); el.value = v; set(v); refreshSliders(); }); }
}
// ---------- 무게중심 수치·균형·범위 맞추기 ----------
function comInfo() {
  const c = C.c, h = C.sp.hull; if (!h.length) return null;
  const cen = h.reduce((s, p) => [s[0] + p[0] / h.length, s[1] + p[1] / h.length], [0, 0]);
  const W0 = S.W[0], f = unit([W0[0][2], 0, W0[2][2]]), l = unit([W0[0][0], 0, W0[2][0]]), d = [c[0] - cen[0], 0, c[2] - cen[1]];
  let edge = 1e9; if (h.length >= 3) for (let i = 0; i < h.length; i++) { const a = h[i], b = h[(i + 1) % h.length], ab = [b[0] - a[0], b[1] - a[1]], L = Math.hypot(...ab) || 1;
    edge = Math.min(edge, ((b[0] - a[0]) * (c[2] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])) / L); }
  return {cen, fwd: dot(d, f), left: dot(d, l), edge: h.length >= 3 ? edge : null};
}
function showCom() {
  const k = comInfo(); if (!k) { $('cominfo').textContent = ''; return; }
  const fb = k.fwd >= 0 ? `앞 ${k.fwd.toFixed(2)}H` : `뒤 ${(-k.fwd).toFixed(2)}H`, lr = k.left >= 0 ? `왼쪽 ${k.left.toFixed(2)}H` : `오른쪽 ${(-k.left).toFixed(2)}H`;
  $('cominfo').textContent = `무게중심: 받침 가운데에서 ${fb} · ${lr}` + (k.edge === null ? ' (받침이 선·점이라 아슬아슬)' : k.edge >= 0 ? `, 가장자리까지 ${k.edge.toFixed(2)}H 안쪽` : `, 가장자리 밖 ${(-k.edge).toFixed(2)}H`);
}
const snapFree = () => { for (const nm of Object.keys(CH)) if (pose.ik[nm] && !locks.has(N[CH[nm][2]])) snapTarget(nm); S = solve(pose); }; // 잠기지 않은 손발 공을 실제 손발 위치로
function balance() {
  push(); const snap = clone(pose); let moved = 0;
  for (let it = 0; it < 40; it++) {
    C = checks(); const k = comInfo(); if (!k) break;
    if (k.edge !== null && k.edge >= 0.12) break;
    const d = [k.cen[0] - C.c[0], 0, k.cen[1] - C.c[2]], L = norm(d); if (L < 0.01) break;
    if (0.6 - moved <= 1e-3) break;
    const st = mul(d, Math.min(L * 0.5, 0.08, 0.6 - moved) / L);
    const keep = clone(pose);
    pose.curves[0].points = pose.curves[0].points.map(p => add(p, st));
    for (const nm of Object.keys(CH)) if (nm.startsWith('arm') && !locks.has(N[CH[nm][2]])) pose.ik[nm].target = add(pose.ik[nm].target, st);
    S = solve(pose);
    if (!S.reach['leg.left'] || !S.reach['leg.right']) { pose = keep; S = solve(pose); break; }
    moved += norm(st);
  }
  S = solve(pose); snapFree(); update(); syncProxy(); refreshSliders();
  const k = comInfo(); setMsg(moved < 1e-3 ? '옮길 필요가 없거나, 다리가 닿는 범위에서 더 옮길 수 없습니다' : `골반·몸통을 ${moved.toFixed(2)}H 옮겼습니다` + (k && k.edge !== null && k.edge < 0 ? ' (다리 길이 때문에 받침 안까지는 못 옮김)' : ''));
}
function clampAxes() {   // 범위 밖 축을 범위 끝으로 (가까운 자세 찾기의 출발점)
  const done = [], left = [];
  for (const s of SIDES) {   // 손목 비틀림은 아래팔로 옮김 (손 방향은 거의 그대로)
    const w = pose.rotations['wrist.' + s]; if (!w || !w.twist || Math.abs(w.twist) < 1) continue;
    const e = rot('elbow.' + s), t = w.twist; e.twist = (e.twist || 0) + t; w.twist = 0; S = solve(pose);
    done.push(`${jname('wrist.' + s)} 비틀림 ${t.toFixed(0)}° → 아래팔`);
  }
  for (const [b, L] of Object.entries(LIM)) for (const n of namesOf(b)) {
    if (IDX[n] === undefined) continue;
    if (b === 'shoulder') { const r = shoulderROM(n); if (r.over > 4) left.push(`${jname(n)} 들림 ${r.e.toFixed(0)}° (이 방향 끝 ${Math.min(r.L, 180).toFixed(0)}°, 손 공을 옮겨 고쳐 주세요)`); }
    for (const a of ['flex', 'abduct', 'twist']) {
      const lim = limOf(n, a); if (!lim) continue;
      const sh = b === 'shoulder'; if (sh && a !== 'twist') continue;
      const sg = a === 'flex' ? 1 : sgn(n), val = () => sh ? shoulderROM(n).twist : sg * measured(n)[a], v = val();
      if (sh ? shoulderROM(n).twOver <= 4 : v >= lim[0] - 4 && v <= lim[1] + 4) continue;
      const goal = Math.max(lim[0], Math.min(lim[1], v));
      const ikr = ikOf(n), hg = a === 'twist' && ikr && ikr[1] === 0 && pose.ik[ikr[0]] && pose.ik[ikr[0]].hinge;
      if (SPJ.includes(n)) {   // 척추: 그 축 둘레로 범위 끝까지 돌림
        setSpine(n, a, goal); S = solve(pose); const v3 = measured(n)[a]; (Math.abs(v3 - goal) < 5 ? done : left).push(`${jname(n)} ${axLabel(n, a)} ${v.toFixed(0)}°→${v3.toFixed(0)}°`);
      } else if (hg) {   // 경첩 사슬 뿌리의 돌림: 팔(다리)을 제 뼈 축으로 돌려서 맞춤
        const sp = pose.ik[ikr[0]], r0 = S.P[CH[ikr[0]][0]], ax = unit(sub(S.P[CH[ikr[0]][1]], r0)), keepT = sp.target.slice(), keepP = sp.pole.slice(), before = Math.abs(v - goal);
        for (const t of [1, -1]) { const R = axisAngle(ax, t * (goal - v)); sp.target = rotAbout(keepT, r0, R); sp.pole = mv(R, keepP); S = solve(pose);
          if (Math.abs(val() - goal) < before - 1) break; sp.target = keepT.slice(); sp.pole = keepP.slice(); S = solve(pose); }
        const v3 = val(); (Math.abs(v3 - goal) < 5 ? done : left).push(`${jname(n)} ${AXK[a]} ${v.toFixed(0)}°→${v3.toFixed(0)}° (팔·다리째 돌림)`);
      } else if (FREE[b] || a === 'twist') {   // 이 값은 직접 돌릴 수 있음
        const g = rot(n), before = Math.abs(v - goal);
        for (const t of [1, -1]) { const old = g[a] || 0; g[a] = old + t * sg * (goal - v); S = solve(pose);
          const v2 = val(); if (Math.abs(v2 - goal) < before - 1) break; g[a] = old; S = solve(pose); }
        const v3 = val(); (Math.abs(v3 - goal) < 5 ? done : left).push(`${jname(n)} ${AXK[a]} ${v.toFixed(0)}°→${v3.toFixed(0)}°`);
      } else left.push(`${jname(n)} ${AXK[a]} ${v.toFixed(0)}° (손·발 공을 옮겨 고쳐 주세요)`);
    }
  }
  const nt = neckTwist(); if (Math.abs(nt) > NECK_TW + 4) {   // 목과 머리를 같은 비율로 줄임
    const k = NECK_TW / Math.abs(nt), a = measured('neck').twist * k, b = measured('head').twist * k; setSpine('neck', 'twist', a); setSpine('head', 'twist', b); S = solve(pose);
    const v = neckTwist(); (Math.abs(v) < NECK_TW + 5 ? done : left).push(`목·머리 합친 비틀림 ${nt.toFixed(0)}°→${v.toFixed(0)}°`); }
  S = solve(pose); return {done, left};
}
// 몸 모양 기준점: 모든 관절 자리 + 머리·가슴·손·발의 앞·옆 방향 점 (비틀림도 잡히게). 끝(손끝·발끝·정수리)은 무게 3
function shapePts() {
  const out = [];
  for (let i = 0; i < N.length; i++) { const w = /hand_tip|toe|head_top/.test(N[i]) ? 3 : 1; out.push([S.P[i], w]);
    if (/^(head|chest|pelvis|wrist|ankle)/.test(N[i]) && !/head_top/.test(N[i])) { const W = mm(S.W[i], FR[i]); out.push([add(S.P[i], mul(unit([W[0][2], W[1][2], W[2][2]]), 0.3)), w], [add(S.P[i], mul(unit([W[0][0], W[1][0], W[2][0]]), 0.3)), w]); } }
  return out;
}
const shapeCost = ref => { const c = shapePts(); let e = 0; for (let k = 0; k < c.length; k++) { const d = sub(c[k][0], ref[k][0]); e += c[k][1] * dot(d, d); } return e; };
const overSum = () => { let e = 0; for (const v of Object.values(overs())) e += v * v; return e; };
// 관절 범위 맞추기: 범위 안이면서 처음 모양(관절 자리·방향)과 가장 가까운 자세.
// 1) 넘은 축을 범위 끝으로 자름 2) 관절마다 세 축으로 조금씩 돌려 보며, 넘음 벌점 + 처음 모양과의 차이가 줄면 받아들임
//    (넘친 몫이 이웃 관절로 퍼짐: 가슴 비틀림 → 허리·목, 손목 → 아래팔). 잠긴 손발은 제자리.
function fitRanges() {
  if (!Object.values(overs()).some(v => v > 0.5)) { setMsg('범위를 넘은 관절이 없습니다'); return; }
  push(); const ref = shapePts(), P0 = S.P.map(p => p.slice()), lockP = [...locks].map(n => [n, S.P[IDX[n]].slice()]), reach0 = {...S.reach};
  const {left} = clampAxes();
  const J = N.filter(n => !/hand_tip|head_top|heel|ball|toe/.test(n)), LAM = 1;
  const okLocks = () => lockP.every(([n, p]) => norm(sub(S.P[IDX[n]], p)) < 1e-4) && Object.keys(reach0).every(k => !reach0[k] || S.reach[k]);
  let J0 = shapeCost(ref) + LAM * overSum(); const t0 = performance.now();
  for (const step of [8, 4, 2, 1, 0.5]) {
    for (let sweep = 0; sweep < 4; sweep++) { let better = false;
      for (const n of J) { const i = IDX[n];
        for (const c of [0, 1, 2]) for (const sg of [1, -1]) {
          const W = mm(S.W[i], FR[i]), ax = [W[0][c], W[1][c], W[2][c]], k0 = snap(), kS = S;
          applyRot(n, axisAngle(ax, sg * step));
          const J1 = okLocks() ? shapeCost(ref) + LAM * overSum() : Infinity;
          if (J1 < J0 - 1e-6) { J0 = J1; better = true; break; }
          pose = k0.p; used = JSON.parse(k0.u); autoC = JSON.parse(k0.a); S = kS;
        } }
      if (!better || performance.now() - t0 > 6000) break; }
    if (performance.now() - t0 > 6000) break; }
  S = solve(pose); snapFree(); update(); syncProxy(); refreshSliders();
  const H = S.P[IDX['head_top']][1] - Math.min(...S.P.map(p => p[1])) || 7.5;
  let mx = 0, at = ''; for (let i = 0; i < N.length; i++) { const d = norm(sub(S.P[i], P0[i])); if (d > mx) { mx = d; at = N[i]; } }
  const rest = Object.entries(overs()).filter(([, v]) => v > 1).map(([k, v]) => k === 'neckhead twist' ? `목·머리 합친 비틀림 ${v.toFixed(0)}°` : `${jname(k.split(' ')[0])} ${AXK[k.split(' ')[1]]} ${v.toFixed(0)}°`);
  lastFit = {maxMove: mx / H, at, rest};
  setMsg(`범위 안으로 옮김: 가장 많이 옮긴 곳 ${jname(at)} 키의 ${(mx / H * 100).toFixed(1)}%` + (rest.length ? ' / 남음: ' + rest.join(', ') + (left.length ? ' (손·발 공을 옮겨 고쳐 주세요)' : '') : ''));
}
let lastFit = null;
$('balance').onclick = balance; $('fitrange').onclick = () => { setMsg('범위 안의 가장 가까운 자세를 찾는 중…'); setTimeout(fitRanges, 30); };
// ---------- 단추 ----------
const push = () => { undo.push(clone(pose)); if (undo.length > 200) undo.shift(); redo = []; };
const setMsg = t => $('msg').textContent = t;
// 경첩으로 옮기기: 팔꿈치·무릎을 굽힘 축으로만 접히게 (옆 꺾임 0). 관절 위치와 아래팔·정강이 방향은 그대로 두고,
// 옆 꺾임이던 몫은 위팔·넓적다리 돌림(뿌리 비틀림, 굽힘 평면이 정함)과 아래 뼈 비틀림으로 넘긴다.
function hingeUp(p) {
  const todo = Object.keys(CH).filter(nm => p.ik && p.ik[nm] && !p.ik[nm].hinge); if (!todo.length) return [];
  p.rotations = p.rotations || {}; const S0 = solve(p), out = [];
  for (const nm of todo) p.ik[nm].hinge = true;
  for (const nm of todo) { const r = N[CH[nm][0]]; if (p.rotations[r]) { delete p.rotations[r].twist; if (!Object.keys(p.rotations[r]).length) delete p.rotations[r]; } }
  const S1 = solve(p);
  for (const nm of todo) {
    const m = CH[nm][1], mn = N[m], d = unit(sub(S1.P[CH[nm][2]], S1.P[m]));
    const xo = [S0.W[m][0][0], S0.W[m][1][0], S0.W[m][2][0]], xn = [S1.W[m][0][0], S1.W[m][1][0], S1.W[m][2][0]];
    const dl = Math.atan2(dot(cross(xn, xo), d), dot(xn, xo)) * R2D;
    if (Math.abs(dl) > 0.05) { const g = p.rotations[mn] = p.rotations[mn] || {}; g.twist = Math.round(((g.twist || 0) + dl) * 1000) / 1000; out.push([mn, dl]); }
  }
  return out;
}
let hingeNote = '';
const reset = () => { const h = hingeUp(pose); hingeNote = h.length ? '팔꿈치·무릎을 경첩으로 옮김 (옆 꺾임 → 위팔·넓적다리 돌림): ' + h.map(([n, v]) => `${jname(n)} 비틀림 ${v > 0 ? '+' : ''}${v.toFixed(0)}°`).join(', ') : '';
  S = solve(pose); clavInit(); update(); refreshSliders(); syncProxy(); if (hingeNote) setMsg(hingeNote); };
$('undo').onclick = () => { if (!undo.length) return; redo.push(clone(pose)); pose = undo.pop(); reset(); };
$('redo').onclick = () => { if (!redo.length) return; undo.push(clone(pose)); pose = redo.pop(); reset(); };
$('desel').onclick = () => select(null);
// 부위 목록: 몸을 누르지 않고 고르기 (몸통은 한 줄, 팔·다리는 왼쪽·오른쪽 칸). 「손가락」은 손목을 고르고 손가락 칸으로 내려감.
(function parts() {
  const box = $('parts'), mid = ['pelvis', 'waist', 'chest', 'neck', 'head'], lr = [['clavicle', '견갑·쇄골'], ['shoulder', '어깨'], ['elbow', '팔꿈치'], ['wrist', '손목'], ['finger', '손가락'], ['hip', '엉덩이'], ['knee', '무릎'], ['ankle', '발목']];
  let h = '<span class="ph">몸통</span><div class="mid">' + mid.filter(n => IDX[n] !== undefined).map(n => `<button class="pt" data-n="${n}">${KOJ[n]}</button>`).join('') + '</div>';
  for (const [b, t] of lr) h += `<span class="ph">${t}</span>` + ['left', 'right'].map(sd => `<button class="pt" data-n="${b === 'finger' ? 'wrist' : b}.${sd}" data-f="${b === 'finger' ? 1 : ''}" aria-label="${KO[sd]}${t}">${KO[sd]}</button>`).join('');
  box.innerHTML = h;
  for (const el of box.querySelectorAll('button.pt')) el.onclick = () => { hidden = false; select(el.dataset.n); need = true; if (el.dataset.f) { const f = $('sliders').querySelector('.fingers'); if (f) f.scrollIntoView({block: 'nearest'}); } };
})();
function markPart() { for (const el of $('parts').querySelectorAll('button.pt')) el.classList.toggle('on', el.dataset.n === sel && !el.dataset.f); }
$('lock').onclick = () => { if (!sel) return; locks.has(sel) ? locks.delete(sel) : locks.add(sel); select(sel); drawLocks(); };
document.querySelectorAll('#views button').forEach(b => b.onclick = () => setYaw(+b.dataset.yaw));
const tog = (id, f) => $(id).onclick = () => { const on = !$(id).classList.contains('on'); $(id).classList.toggle('on', on); f(on); need = true; };
tog('t_mesh', on => { if (body) body.visible = on; if (headMesh) headMesh.visible = on; if (hairMesh) hairMesh.visible = on && hairOn; });
tog('t_hair', on => hairShow(on));
tog('t_bone', on => { bones.visible = on; });
tog('t_contact', on => { CONTACT = on; update(); });   // 맞닿음 처리 (contact.js)
function markMusBtns() {   // 지금 값과 같은 체지방 단계 단추·체형 단추를 켬
  for (const b of $('mus_steps').children) b.classList.toggle('on', Math.abs(+b.dataset.v - FAT) < 1e-6);
  for (const b of $('mus_builds').children) b.classList.toggle('on', Math.abs(+b.dataset.m - MUSC) < 1e-6 && Math.abs(+b.dataset.f - FAT) < 1e-6); }
function setBuild(mv, fv) {   // 근육량·체지방을 한꺼번에 (몸은 한 번만 다시 만듦)
  const em = $('mus_m'), ef = $('mus_f'); em.value = mv; ef.value = fv; MUSC = +em.value; FAT = +ef.value;
  $('mus_m_o').value = MUSC.toFixed(2); $('mus_f_o').value = FAT.toFixed(2); markMusBtns(); update(); }
for (const [id, set] of [['mus_m', v => { MUSC = v; }], ['mus_f', v => { FAT = v; }]]) {
  const el = $(id), o = $(id + '_o'); el.addEventListener('input', () => { set(+el.value); o.value = (+el.value).toFixed(2); markMusBtns(); update(); });
}
tog('t_hand', on => { showH = on; });
function mirror(from, to) {
  push(); const c = S.P[0], nx = unit(mv(S.W[0], [1, 0, 0]));
  const mP = q => sub(q, mul(nx, 2 * dot(sub(q, c), nx))), mV = v => sub(v, mul(nx, 2 * dot(v, nx)));
  for (const part of ['arm', 'leg']) { const a = pose.ik[part + '.' + from], b = pose.ik[part + '.' + to]; b.target = mP(a.target); b.pole = mV(a.pole); }
  for (const base of ['clavicle', 'shoulder', 'elbow', 'wrist', 'hand_tip', 'hip', 'knee', 'ankle']) {
    const r = pose.rotations[base + '.' + from]; if (!r) { delete pose.rotations[base + '.' + to]; continue; }
    const o = {}; if ('flex' in r) o.flex = r.flex; if ('abduct' in r) o.abduct = -r.abduct; if ('twist' in r) o.twist = -r.twist; pose.rotations[base + '.' + to] = o; }
  for (const k of Object.keys(pose.values || {})) if (k.startsWith('hand.' + to + '.')) delete pose.values[k];
  for (const [k, v] of Object.entries(pose.values || {})) if (k.startsWith('hand.' + from + '.')) pose.values['hand.' + to + k.slice(5 + from.length)] = v;
  reset(); setMsg((from === 'left' ? '왼쪽 → 오른쪽' : '오른쪽 → 왼쪽') + ' 복사했습니다');
}
$('m_lr').onclick = () => mirror('left', 'right'); $('m_rl').onclick = () => mirror('right', 'left');
const psel = $('preset'); let saved = [];
const esc = s => String(s).replace(/[&<>"']/g, c => '&#' + c.charCodeAt(0) + ';');
function fillPresets() {
  psel.innerHTML = '<option value="">자세 불러오기…</option>' + D.presets.map((p, i) => `<option value="p${i}">${esc(p.name)}</option>`).join('') +
    saved.map((d, i) => `<option value="s${i}">저장: ${esc(d.name)}</option>`).join('');
}
fillPresets();
function loadPose(p, name) {
  if (!p || p.format !== 'drawsmith.pose/1' || !p.curves || !p.ik) { setMsg('IK 형식의 자세 파일이 아닙니다 (curves·ik 필요)'); return; }
  push(); pose = clone(p); pose.rotations = pose.rotations || {}; $('pname').value = name || ''; reset(); setMsg('불러왔습니다: ' + (name || '') + (hingeNote ? ' · ' + hingeNote : ''));
}
psel.addEventListener('change', () => { const v = psel.value; if (!v) return; const d = v[0] === 'p' ? D.presets[+v.slice(1)] : saved[+v.slice(1)]; loadPose(d.pose, d.name); psel.value = ''; });
const exportPose = () => { const p = clone(pose); const nm = $('pname').value.trim() || '이름 없는 자세';
  p.reference = {subject: nm, source: '자세 편집기 (총사령관 직접)', license: 'own'}; p.camera = p.camera || {view: 'three_quarter_left'};
  const r6 = a => a.map(x => Math.round(x * 1e5) / 1e5); p.curves.forEach(c => c.points = c.points.map(r6)); for (const k in p.ik) { p.ik[k].target = r6(p.ik[k].target); p.ik[k].pole = r6(p.ik[k].pole); }
  for (const j in p.rotations) { for (const a in p.rotations[j]) p.rotations[j][a] = Math.round(p.rotations[j][a] * 10) / 10; if (!Object.keys(p.rotations[j]).length) delete p.rotations[j]; }
  return {nm, p}; };
$('copy').onclick = async () => { const t = JSON.stringify(exportPose().p, null, 1); try { await navigator.clipboard.writeText(t); setMsg('자세 파일을 복사했습니다'); } catch { $('paste').value = t; $('paste').closest('details').open = true; setMsg('복사가 막혔습니다. 아래 칸에서 직접 복사하세요'); } };
$('loadp').onclick = () => { try { loadPose(JSON.parse($('paste').value), ''); } catch { setMsg('JSON을 읽지 못했습니다'); } };
let db = null;
$('save').onclick = async () => {
  const {nm, p} = exportPose(); if (!db) { setMsg('저장소에 연결되지 않았습니다. 파일 복사를 쓰세요'); return; }
  let h = 0; for (const c of nm) h = (h * 31 + c.codePointAt(0)) >>> 0;
  const id = 'p' + h.toString(36);
  try { await db.doc('poses/' + id).set({name: nm, json: JSON.stringify(p), updated: new Date().toISOString()}); setMsg('저장했습니다: ' + nm); }
  catch (e) { setMsg('저장하지 못했습니다: ' + String(e && e.message || e).slice(0, 80)); }
};
(async () => { try { db = await window.claude?.use?.('db'); if (!db) return; db.collection('poses').onSnapshot(q => { saved = q.docs.map(d => { const v = d.data(); try { return v && v.json ? {name: v.name, updated: v.updated, pose: JSON.parse(v.json)} : null; } catch { return null; } }).filter(d => d && d.pose).sort((a, b) => String(b.updated).localeCompare(String(a.updated))); fillPresets(); }); } catch {} })();
const hot = window.claude?.hot;
hot?.snapshot?.(() => ({pose, name: $('pname').value}));
const start = d => { if (!d || !d.pose) {}  if (d && d.pose) { pose = d.pose; $('pname').value = d.name || ''; } else $('pname').value = D.presets[0].name; reset(); select(null); };
hot?.ready ? hot.ready(start) : start(hot?.data);
resize(); update(); render();
// 무작위 조작 시험: 관절을 골라 무작위 축으로 돌리기(고리와 같은 길) n번. 결과 = 처음보다 더 넘은 값의 최대(°)와 그 관절. 4° 안이면 통과.
function fuzz(n = 300, seed = 1) {
  let r = seed; const rnd = () => (r = (r * 16807) % 2147483647) / 2147483647, J = N.filter(x => !/hand_tip|head_top|heel|ball|toe/.test(x)), keep = clone(pose), base = overs(); let worst = [0, ''];
  for (let k = 0; k < n; k++) { const j = J[Math.floor(rnd() * J.length)], ax = unit([rnd() - .5, rnd() - .5, rnd() - .5]), deg = (rnd() - .5) * 60;
    limited(t => applyRot(j, axisAngle(ax, deg * t)));
    for (const [key, e] of Object.entries(overs())) { const d = e - (base[key] || 0); if (d > worst[0]) worst = [d, key]; } }
  pose = keep; reset(); return {over: +worst[0].toFixed(2), at: worst[1], ok: worst[0] <= 4};
}
window.__pe = {shoulderROM: n => shoulderROM(n), measured: n => measured(n), limOf, setSpine, fuzz, fitRanges, clampAxes, dragNape, limited: (f, skip) => limited(f, skip), overs: () => overs(), get lastFit() { return lastFit; }, dragTip, tipPos, fingerVal, getV, setV, applyHand, touchTips, fingerOverlap, thumbOverlap, fingerSegs, HANDS, clavFollow, assist: nm => { used = {}; assist(nm); }, dragAcro, acroPos, protractOf, elevOf, solve, presets: D.presets, names: N, get S() { return S; }, get MUS() { return MUS; }, get CON() { return CON; }, update: () => update(), get pose() { return pose; }, set pose(p) { pose = p; reset(); }, mirror, applyRot, select, skin: () => MESH && skin(new Float32Array(3 * MESH.count)), checks: () => checks().out, gfx: {renderer, scene, cam, handles, setYaw, gizmo, orbit}};

cvs.addEventListener('pointerleave', () => { ptr = null; need = true; });
