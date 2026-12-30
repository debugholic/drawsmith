// ---------- 무게·검사 ----------
const M = D.mass;
function com() {
  const P = S.P, j = n => P[IDX[n]], mid = (a, b) => mul(add(j(a), j(b)), 0.5);
  const seg = [[M.head_neck, mid('head', 'head_top')], [M.trunk, mul(add(add(j('pelvis'), j('chest')), j('neck')), 1/3)]];
  for (const s of SIDES) seg.push([M.upper_arm, mid('shoulder.'+s, 'elbow.'+s)], [M.forearm, mid('elbow.'+s, 'wrist.'+s)], [M.hand, mid('wrist.'+s, 'hand_tip.'+s)],
    [M.thigh, mid('hip.'+s, 'knee.'+s)], [M.shin, mid('knee.'+s, 'ankle.'+s)], [M.foot, mid('ankle.'+s, 'ball_big.'+s)]);
  const w = seg.reduce((a, s) => a + s[0], 0); return seg.reduce((a, s) => add(a, mul(s[1], s[0] / w)), [0,0,0]);
}
// 발끝으로 섬: 발등을 편 발에서, 발가락까지 거의 곧게 섰는가. 그러면 발볼이 아니라 발끝이 바닥에 닿음
const POINT_DEG = 62;
// 발등의 범위 (도). 발레 무용수가 발끝으로 설 때 발목 관절이 57.6도로 전체의 약 70%이고 나머지를 발의 뼈들이 맡음 (Russell 외, https://wlv.openrepository.com/items/e14b927b-36c1-42dc-b36d-dd26fb1008c1): 57.6 / 0.7 × 0.3 ≈ 25도, 편차를 더해 30. 발등 쪽은 판단값
const ARCH = [-10, 30];
function toeTip(s) {   // 발가락의 굽힘까지 넣은 발끝 자리와 발가락이 내려가는 각도
  const g = S.arch && S.arch[s]; if (!g || !(g.deg > 0)) return null; const T = toeFlesh(s), k = IDX['ankle.' + s], P = n => S.P[IDX[n + '.' + s]], b = mul(add(P('ball_big'), P('ball_small')), 0.5), end = T ? add(g.piv, mv(axisAngle(g.ax, g.deg), sub(add(S.P[k], mv(S.W[k], T)), g.piv))) : P('toe'), t = (pose.values || {})['foot.' + s + '.toes'] || 0, v = mv(axisAngle(g.ax, t), sub(end, b));
  return {p: add(b, v), down: -Math.atan2(v[1], Math.hypot(v[0], v[2])) * R2D, ax: g.ax};
}
const onPoint = s => { const t = toeTip(s); return !!t && t.down > POINT_DEG; };
function support() {
  const pts = [], tips = []; for (const s of SIDES) for (const q of ['heel','ball_big','ball_small','toe']) pts.push(S.P[IDX[q+'.'+s]]);
  for (const s of SIDES) if (onPoint(s)) { const t = toeTip(s), f = unit(cross(t.ax, [0, 1, 0])); for (const [a, c] of [[0.09, 0.05], [0.09, -0.05], [-0.09, 0.05], [-0.09, -0.05]]) tips.push(add(t.p, add(mul(t.ax, a), mul(f, c)))); }   // 발가락 끝들이 바닥을 딛는 자리
  const g = Math.min(...pts.filter((_, i) => i % 4 !== 3).concat(tips).map(p => p[1])); pts.push(...tips);   // 바닥 높이는 뒤꿈치·발볼로 (발끝 관절은 발가락이 젖혀져도 곧게 뻗은 자리라 바닥 밑으로 감)
  for (const s of SIDES) { const w = S.P[IDX['wrist.'+s]], t = S.P[IDX['hand_tip.'+s]]; if (w && t && w[1] < g + 0.3 && t[1] < g + 0.3) pts.push([w[0], g, w[2]], [t[0], g, t[2]]); }   // 바닥을 짚은 손도 받침
  for (const s of SIDES) { const k = S.P[IDX['knee.'+s]]; if (k && k[1] < g + 0.3) pts.push([k[0], g, k[2]]); }   // 바닥에 꿇은 무릎도 받침
  const c = pts.filter(p => p[1] < g + 0.12).map(p => [p[0], p[2]]);
  c.sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  const cr = (o, a, b) => (a[0]-o[0])*(b[1]-o[1]) - (a[1]-o[1])*(b[0]-o[0]), lo = [], up = [];
  for (const p of c) { while (lo.length > 1 && cr(lo[lo.length-2], lo[lo.length-1], p) <= 0) lo.pop(); lo.push(p); }
  for (const p of c.slice().reverse()) { while (up.length > 1 && cr(up[up.length-2], up[up.length-1], p) <= 0) up.pop(); up.push(p); }
  return {g, hull: lo.slice(0, -1).concat(up.slice(0, -1))};
}
function inside(h, p) {
  if (h.length < 3) { if (!h.length) return false; let best = 1e9; for (let i = 0; i < h.length; i++) { const a = h[i], b = h[(i+1)%h.length]; const ab = [b[0]-a[0], b[1]-a[1]], l = ab[0]*ab[0]+ab[1]*ab[1] || 1; const t = Math.max(0, Math.min(1, ((p[0]-a[0])*ab[0]+(p[1]-a[1])*ab[1]) / l)); best = Math.min(best, Math.hypot(a[0]+t*ab[0]-p[0], a[1]+t*ab[1]-p[1])); } return best < 0.1; }
  let s = 0; for (let i = 0; i < h.length; i++) { const a = h[i], b = h[(i+1)%h.length]; const c = (b[0]-a[0])*(p[1]-a[1]) - (b[1]-a[1])*(p[0]-a[0]); if (c < -0.03) return false; } return true;
}
const R = D.ranges, LIM = {
  'elbow': {flex: [-R.elbow.extension, R.elbow.flexion], hinge: 12, ...(R.forearm ? {twL: [-R.forearm.supination, R.forearm.pronation]} : {})},   // 비틀림 = 아래팔 엎침(+)·뒤침(-)
  'knee': {flex: [-R.knee.extension, R.knee.flexion], hinge: 12, twL: [-25, 25]},   // 무릎 비틀림: 굽혔을 때 정강이 돌림 (판단값)
  // 발목 축 (렌더로 확인): 비틀림 = 발 긴 축 둘레 옆 기울기 (− 안쪽 들림·+ 바깥 들림), 벌림 = 세로축 둘레 발끝 돌림 (+ 바깥)
  'ankle': {flex: [-R.ankle.plantarflexion, R.ankle.dorsiflexion], twL: R.ankle.inversion != null ? [-R.ankle.inversion, R.ankle.eversion] : [-35, 15], abL: [-20, 20]},   // 발끝 돌림 ±20 (판단값)
  'wrist': {flex: [-R.wrist.extension, R.wrist.flexion], ...(R.wrist.ulnar_deviation != null ? {abL: [-R.wrist.ulnar_deviation, R.wrist.radial_deviation]} : {}), twL: [-5, 5]},   // 손목 자체 비틀림은 거의 없음
  'hip': {flex: [-R.hip.extension, R.hip.flexion], abL: [-R.hip.adduction, R.hip.abduction], twL: [-R.hip.external_rotation, R.hip.internal_rotation]},
  'shoulder': {flex: [-R.shoulder.extension, R.shoulder.flexion], abL: [-R.shoulder.adduction, R.shoulder.abduction], twL: [-R.shoulder.external_rotation, R.shoulder.internal_rotation]},
  // 쇄골·견갑 (흉쇄관절): 굽힘 = 올림(+)·내림, 벌림(몸 기준) = 모음(+)·내밈(−). 체형 파일에 없으면 흔한 값.
  'clavicle': (G => ({flex: [-G.depression, G.elevation], abL: [-G.protraction, G.retraction], twL: [-50, 50]}))(R.shoulder_girdle || {elevation: 45, depression: 10, protraction: 30, retraction: 25}),   // 쇄골 제 축 돌림 (판단값)
  // 척추 (가운데 관절, 몸 기준 = 값 그대로): 굽힘 = 숙임(+)·젖힘, 벌림 = 옆 기울기, 비틀림. 체형 파일에 값이 없으면 흔한 값.
  // 허리 = 요추(골반→허리 관절 위), 가슴 = 흉추, 목 = 경추.
  'waist': (G => ({flex: [-G.extension, G.flexion], abL: [-G.lateral_flexion, G.lateral_flexion], twL: [-G.rotation, G.rotation]}))(R.waist && R.waist.flexion != null ? R.waist : {flexion: 60, extension: 25, lateral_flexion: 25, rotation: 15}),
  'chest': (G => ({flex: [-G.extension, G.flexion], abL: [-G.lateral_flexion, G.lateral_flexion], twL: [-G.rotation, G.rotation]}))(R.chest && R.chest.flexion != null ? R.chest : {flexion: 35, extension: 20, lateral_flexion: 20, rotation: 35}),
  'neck': (G => ({flex: [-G.extension, G.flexion], abL: [-G.lateral_flexion, G.lateral_flexion], twL: [-G.rotation, G.rotation]}))(R.neck && R.neck.flexion != null ? R.neck : {flexion: 45, extension: 45, lateral_flexion: 45, rotation: 60}),
  'head': {flex: [-30, 35], abL: [-20, 20], twL: [-40, 40]},   // 머리 = 목 위 (환추·축추) 몫 (판단값)
};
// 목과 머리를 합친 비틀림 한도 (도). 목 60과 머리 40을 따로만 보면 합쳐 100까지 돌아 목이 꼬임. 건강한 어른의 목은 한쪽으로 80쯤 돌고, 그 끝에서는 꼬여 보이므로 조금 안쪽 (판단값). 체형 파일 neck.rotation_total이 있으면 그 값
const NECK_TW = R.neck && R.neck.rotation_total != null ? R.neck.rotation_total : 70;
function neckTwist() { const tw = n => localAngles(mm(tr(S.W[PAR[IDX[n]]]), S.W[IDX[n]]), FR[IDX[n]]).twist; return IDX.neck === undefined || IDX.head === undefined ? 0 : tw('neck') + tw('head'); }   // 가슴에서 얼굴까지 (왼쪽 +)
// 어깨 (공 관절): 오일러 굽힘·벌림은 팔을 90° 넘게 들면 뒤엉킨다 (머리 위로 든 팔이 「굽힘 -60°」로 읽혀 멈춤).
// 그래서 어깨는 가슴 기준 위팔 방향으로 잰다: 들림 e (아래로 내린 팔 0°, 머리 위 180°)와 방향 φ (앞 0°, 바깥 90°, 뒤 ±180°, 안쪽 -90°).
// 방향마다 들 수 있는 끝 L(φ): 앞(굽힘) 180, 옆(벌림) 180, 뒤(젖힘) 60, 안쪽(모음) 40은 체형 파일 범위.
// 가로 모음(팔을 가슴 앞으로 가로질러, -45°) 135, 뒤 바깥(135°) 120, 뒤 안쪽(-135°) 50은 판단값.
// 머리 위 둘레(수직에서 SHC(φ)° 안)는 어느 쪽에서 왔든 됨 (뒤로 20°, 뒤 바깥 30°, 그 밖 35°, 판단값).
// 비틀림: 내린 팔(가슴 기준 아래)에서 지금 방향까지 가장 짧게 돌린 기준 틀과 견준 위팔 제 축 돌림 (팔을 앞·옆 어느 쪽으로 들어도 0에서 안 바뀜).
// 0점은 팔을 곧게 내리고 팔꿈치가 뒤를 향한 자세 (shoulderCalib). 머리 위(수직 근처)는 기준이 갈리므로 들림 120°부터 범위를 넓혀 165°에서 풉니다.
const SHL = (() => { const r = R.shoulder; return [[-180, r.extension], [-135, 50], [-90, r.adduction], [-45, 135], [0, r.flexion], [90, r.abduction], [135, 120], [180, r.extension]]; })();
const SHC = [[-180, 20], [-135, 25], [-90, 35], [-45, 35], [0, 35], [90, 35], [135, 30], [180, 20]];
const lerpT = (T, x) => { for (let k = 1; k < T.length; k++) if (x <= T[k][0]) { const [a, va] = T[k - 1], [b, vb] = T[k]; return va + (vb - va) * (x - a) / (b - a); } return T[T.length - 1][1]; };
function swingVec(a, b, v) {   // a→b로 가장 짧게 돌리는 회전을 v에 적용
  const ax = cross(a, b), s = norm(ax), c = dot(a, b); if (s < 1e-9) return c > 0 ? v : mul(v, -1);
  return mv(axisAngle(mul(ax, 1 / s), Math.atan2(s, c) * 180 / Math.PI), v);
}
function shoulderCalib() {   // 팔을 곧게 내리고 팔꿈치가 뒤를 향한 자세의 비틀림 = 0
  const keep = S, p = clone(pose); p.rotations = {}; const S0 = solve(p);
  for (const s of SIDES) { const sh = S0.P[IDX['shoulder.' + s]], up = unit(sub(S0.P[IDX['neck']], S0.P[IDX['chest']])), back = unit(reject(mv(S0.W[IDX['chest']], [0, 0, -1]), up));
    const len = norm(sub(S0.P[IDX['elbow.' + s]], sh)) + norm(sub(S0.P[IDX['wrist.' + s]], S0.P[IDX['elbow.' + s]]));
    p.ik['arm.' + s] = {target: add(sh, mul(up, -0.97 * len)), pole: back, hinge: true}; }
  S = solve(p); SHT0.left = SHT0.right = 0; for (const s of SIDES) SHT0[s] = shoulderROM('shoulder.' + s).raw; S = keep;
}
function shoulderROM(n) {
  if (SHT0.left === undefined && pose.ik) shoulderCalib();
  const s = n.split('.')[1], sg = s === 'right' ? -1 : 1, i = IDX[n], Wc = S.W[IDX['chest']];
  const fwd = unit(mv(Wc, [0, 0, 1])), up = unit(reject(sub(S.P[IDX['neck']], S.P[IDX['chest']]), fwd));
  let lat = unit(cross(up, fwd)); if (dot(lat, sub(S.P[i], S.P[IDX['chest']])) < 0) lat = mul(lat, -1);
  const u = unit(sub(S.P[IDX['elbow.' + s]], S.P[i]));
  const e = Math.acos(Math.max(-1, Math.min(1, -dot(u, up)))) * 180 / Math.PI;
  const phi = Math.atan2(dot(u, lat), dot(u, fwd)) * 180 / Math.PI;
  const L = lerpT(SHL, phi), cap = 180 - lerpT(SHC, phi), over = Math.max(0, Math.min(e - L, cap - e));
  const W = mm(S.W[i], FR[i]), p = unit(reject([W[0][0], W[1][0], W[2][0]], u)), down = mul(up, -1);
  const ref = unit(reject(swingVec(down, u, fwd), u));
  const raw = sg * Math.atan2(dot(cross(ref, p), u), dot(ref, p)) * 180 / Math.PI;
  const twist = ((raw - (SHT0[s] || 0)) % 360 + 540) % 360 - 180;
  const TL = LIM.shoulder.twL, w = Math.max(0, Math.min(1, (e - 120) / 45)), twOver = w >= 1 ? 0 : Math.max(0, TL[0] - 90 * w - twist, twist - TL[1] - 90 * w);
  return {e, phi, L, cap, over, twist, twOver, raw};
}
const SHT0 = {};   // 어깨 비틀림 0점 (쪽마다 뼈 틀이 달라서): 앱이 처음에 shoulderCalib으로 잰다
// 손 값 범위 [낮음, 높음, 이름]. 굽힘 묶음은 마디마다 배수로 나뉘고(뿌리 0.95·가운데 1·끝 0.5), 마디 몫(.1 .2 .3)은 그 위에 더함.
// 벌림: 전체(spread)는 가운데 기준 부채꼴, 손가락마다(.spread)는 + = 가운데에서 멀어짐(가운데는 + = 엄지 쪽). 음수 = 모음, 꼬기는 더 깊은 모음.
const HNAME = {thumb: '엄지', index: '검지', middle: '중지', ring: '약지', little: '소지'};
const HR = {curl: [0, 100], thumb: [0, 80], spread: [-3, 25], fspread: [-25, 20], j1: [-30, 40], j2: [-20, 40], j3: [-20, 40], lift: [-20, 60], cross: [-20, 60], opp: [-10, 60]};
function handRange(key) {
  const p = key.split('.'), f = p[0], NM = {1: '뿌리 마디', 2: '가운데 마디', 3: '끝 마디'};
  if (key === 'spread') return [...HR.spread, '손가락 벌림'];
  if (!HNAME[f]) return null;
  if (p.length === 1) return [...(f === 'thumb' ? HR.thumb : HR.curl), HNAME[f] + ' 굽힘'];
  if (p[1] === 'spread') return [...HR.fspread, HNAME[f] + ' 벌림'];
  if (NM[p[1]]) return [...HR['j' + p[1]], HNAME[f] + ' ' + NM[p[1]]];
  if (f === 'thumb' && HR[p[1]]) return [...HR[p[1]], '엄지 ' + {lift: '들기', cross: '가로지르기', opp: '맞섬'}[p[1]]];
  return null;
}
const SPINE = ['waist', 'chest', 'neck', 'head'];
const namesOf = b => SPINE.includes(b) ? [b] : SIDES.map(s => b + '.' + s);
const KO = {head: '머리', waist: '허리', chest: '가슴', neck: '목', clavicle: '견갑', elbow: '팔꿈치', knee: '무릎', ankle: '발목', wrist: '손목', hip: '엉덩이', shoulder: '어깨', left: '왼', right: '오른'};
function checks() {
  const out = [], bad = new Set(), c = com(), sp = support(), ok = inside(sp.hull, [c[0], c[2]]);
  out.push([ok ? '무게중심이 받침 위에 있습니다' : '무게중심이 받침 밖입니다. 이대로면 넘어집니다', ok ? 'good' : 'bad']);
  for (const [nm, r] of Object.entries(S.reach)) if (!r) { const ch = CH[nm], gap = norm(sub(pose.ik[nm].target, S.P[ch[0]])) - norm(OFF[ch[1]]) - norm(OFF[ch[2]]), arm = nm.startsWith('arm');   // 공이 팔·다리 길이 밖
    out.push([`${KO[nm.split('.')[1]]}${arm ? '손' : '발'}이 공까지 못 갑니다: ${arm ? '팔' : '다리'} 길이 초과 (${Math.max(0, gap).toFixed(2)}H 모자람${locks.has(N[ch[2]]) ? ', 잠금' : ''})`, 'bad']); }
  for (const [b, L] of Object.entries(LIM)) for (const n of namesOf(b)) {
    const s = n.split('.')[1], i = IDX[n]; if (i === undefined) continue;
    if (b === 'shoulder') { const r = shoulderROM(n), msgs = [];   // 공 관절: 방향(들림·쪽)과 비틀림
      if (r.over > 4) msgs.push(Math.abs(r.phi) > 112 ? '뒤로 너무 젖힘' : r.phi < -22 ? '안쪽으로 너무 모음' : '너무 들어 올림');
      if (r.twOver > 4) msgs.push('돌림 범위 밖');
      const side = Math.abs(r.phi) > 112 ? '뒤로' : r.phi < -67 ? '안쪽으로' : r.phi < -22 ? '앞 안쪽으로' : r.phi < 22 ? '앞으로' : r.phi < 67 ? '앞 옆으로' : '옆으로';
      if (msgs.length) { out.push([KO[s] + KO[b] + ': ' + msgs.join(', ') + ` (${side} ${r.e.toFixed(0)}° 들림, 비틀림 ${r.twist.toFixed(0)}°)`, 'bad']); bad.add(i); }
      continue; }
    const a = localAngles(mm(tr(S.W[PAR[i]]), S.W[i]), FR[i]), sg = s === 'right' ? -1 : 1, tol = 4, msgs = [], sp = SPINE.includes(b);
    if (a.flex < L.flex[0] - tol) msgs.push(b === 'clavicle' ? '너무 내림' : b === 'elbow' || b === 'knee' ? '반대로 꺾임(과신전)' : '뒤로 너무 젖힘');
    if (a.flex > L.flex[1] + tol) msgs.push(b === 'clavicle' ? '너무 올림' : sp ? '너무 숙임' : '너무 많이 굽힘');
    if (L.hinge && Math.abs(a.abduct) > L.hinge) msgs.push('옆으로 꺾임 (경첩 관절)');
    if (L.abL) { const v = a.abduct * sg; if (v < L.abL[0] - tol || v > L.abL[1] + tol) msgs.push(b === 'clavicle' ? (v < 0 ? '너무 내밈' : '너무 모음') : sp ? '옆으로 너무 기욺' : '벌림·모음 범위 밖'); }
    if (L.twL) { const v = a.twist * sg; if (v < L.twL[0] - tol || v > L.twL[1] + tol) msgs.push(sp ? '너무 비틂' : '돌림 범위 밖'); }
    const val = sp ? `숙임 ${a.flex.toFixed(0)}°, 옆 ${a.abduct.toFixed(0)}°, 비틀림 ${a.twist.toFixed(0)}°` : b === 'clavicle' ? `올림 ${a.flex.toFixed(0)}°, ${a.abduct * sg < 0 ? '내밈 ' + (-a.abduct * sg).toFixed(0) : '모음 ' + (a.abduct * sg).toFixed(0)}°` : `굽힘 ${a.flex.toFixed(0)}°`;
    if (msgs.length) { out.push([(s ? KO[s] : '') + KO[b] + ': ' + msgs.join(', ') + ` (${val})`, 'bad']); bad.add(i); }
  }
  { const t = neckTwist(); if (Math.abs(t) > NECK_TW + 4) { out.push([`목·머리: 합쳐서 너무 비틂 (${Math.abs(t).toFixed(0)}°, 한도 ${NECK_TW}°)`, 'bad']); bad.add(IDX.neck); } }
  // 손가락 (자세 values): HR 표 (손가락 굽힘 묶음, 마디 몫, 벌림, 엄지 세 축)
  for (const [k, v] of Object.entries(pose.values || {})) { const m = /^hand\.(left|right)\.(.+)$/.exec(k); if (!m) continue; const r = handRange(m[2]); if (!r) continue;
    if (v < r[0] - 4 || v > r[1] + 4) out.push([KO[m[1]] + '손 ' + r[2] + ': 범위 밖 (' + v + ', ' + r[0] + '~' + r[1] + ')', 'bad']); }
  for (const s of SIDES) { const v = (pose.values || {})['foot.' + s + '.arch']; if (v !== undefined && (v < ARCH[0] - 4 || v > ARCH[1] + 4)) out.push([`${KO[s]}발등: 범위 밖 (${v}, ${ARCH[0]}~${ARCH[1]})`, 'bad']); }
  if (typeof handWarn === 'function') out.push(...handWarn());
  if (out.length === 1 && ok) out.push(['관절 범위 문제 없음', 'good']);
  return {out, bad, c, sp, ok};
}
