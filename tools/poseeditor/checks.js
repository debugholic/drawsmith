// ---------- 무게·검사 ----------
const M = D.mass;
function com() {
  const P = S.P, j = n => P[IDX[n]], mid = (a, b) => mul(add(j(a), j(b)), 0.5);
  const seg = [[M.head_neck, mid('head', 'head_top')], [M.trunk, mul(add(add(j('pelvis'), j('chest')), j('neck')), 1/3)]];
  for (const s of SIDES) seg.push([M.upper_arm, mid('shoulder.'+s, 'elbow.'+s)], [M.forearm, mid('elbow.'+s, 'wrist.'+s)], [M.hand, mid('wrist.'+s, 'hand_tip.'+s)],
    [M.thigh, mid('hip.'+s, 'knee.'+s)], [M.shin, mid('knee.'+s, 'ankle.'+s)], [M.foot, mid('ankle.'+s, 'ball_big.'+s)]);
  const w = seg.reduce((a, s) => a + s[0], 0); return seg.reduce((a, s) => add(a, mul(s[1], s[0] / w)), [0,0,0]);
}
function support() {
  const pts = []; for (const s of SIDES) for (const q of ['heel','ball_big','ball_small','toe']) pts.push(S.P[IDX[q+'.'+s]]);
  const g = Math.min(...pts.map(p => p[1])); const c = pts.filter(p => p[1] < g + 0.12).map(p => [p[0], p[2]]);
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
  'ankle': {flex: [-R.ankle.plantarflexion, R.ankle.dorsiflexion], abL: R.ankle.inversion != null ? [-R.ankle.inversion, R.ankle.eversion] : [-35, 15], twL: [-25, 25]},   // 벌림 = 안쪽 들림(−)·바깥 들림, 비틀림 = 발끝 돌림 (판단값)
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
const SPINE = ['waist', 'chest', 'neck', 'head'];
const namesOf = b => SPINE.includes(b) ? [b] : SIDES.map(s => b + '.' + s);
const KO = {head: '머리', waist: '허리', chest: '가슴', neck: '목', clavicle: '견갑', elbow: '팔꿈치', knee: '무릎', ankle: '발목', wrist: '손목', hip: '엉덩이', shoulder: '어깨', left: '왼', right: '오른'};
function checks() {
  const out = [], bad = new Set(), c = com(), sp = support(), ok = inside(sp.hull, [c[0], c[2]]);
  out.push([ok ? '무게중심이 받침(발) 위에 있습니다' : '무게중심이 받침 밖입니다. 이대로면 넘어집니다', ok ? 'good' : 'bad']);
  for (const [nm, r] of Object.entries(S.reach)) if (!r) out.push([(nm.startsWith('arm') ? '팔' : '다리') + '(' + KO[nm.split('.')[1]] + ')이 목표에 닿지 않습니다', 'bad']);
  for (const [b, L] of Object.entries(LIM)) for (const n of namesOf(b)) {
    const s = n.split('.')[1], i = IDX[n]; if (i === undefined) continue;
    const a = localAngles(mm(tr(S.W[PAR[i]]), S.W[i]), FR[i]), sg = s === 'right' ? -1 : 1, tol = 4, msgs = [], sp = SPINE.includes(b);
    if (a.flex < L.flex[0] - tol) msgs.push(b === 'clavicle' ? '너무 내림' : b === 'elbow' || b === 'knee' ? '반대로 꺾임(과신전)' : '뒤로 너무 젖힘');
    if (a.flex > L.flex[1] + tol) msgs.push(b === 'clavicle' ? '너무 올림' : sp ? '너무 숙임' : '너무 많이 굽힘');
    if (L.hinge && Math.abs(a.abduct) > L.hinge) msgs.push('옆으로 꺾임 (경첩 관절)');
    if (L.abL) { const v = a.abduct * sg; if (v < L.abL[0] - tol || v > L.abL[1] + tol) msgs.push(b === 'clavicle' ? (v < 0 ? '너무 내밈' : '너무 모음') : sp ? '옆으로 너무 기욺' : '벌림·모음 범위 밖'); }
    if (L.twL) { const v = a.twist * sg; if (v < L.twL[0] - tol || v > L.twL[1] + tol) msgs.push(sp ? '너무 비틂' : '돌림 범위 밖'); }
    const val = sp ? `숙임 ${a.flex.toFixed(0)}°, 옆 ${a.abduct.toFixed(0)}°, 비틀림 ${a.twist.toFixed(0)}°` : b === 'clavicle' ? `올림 ${a.flex.toFixed(0)}°, ${a.abduct * sg < 0 ? '내밈 ' + (-a.abduct * sg).toFixed(0) : '모음 ' + (a.abduct * sg).toFixed(0)}°` : `굽힘 ${a.flex.toFixed(0)}°`;
    if (msgs.length) { out.push([(s ? KO[s] : '') + KO[b] + ': ' + msgs.join(', ') + ` (${val})`, 'bad']); bad.add(i); }
  }
  // 손가락 (자세 values): 굽힘 0~95 (엄지 0~70), 벌림 -10~25
  const FK = {thumb: ['엄지', 70], index: ['검지', 95], middle: ['중지', 95], ring: ['약지', 95], little: ['소지', 95], spread: ['손가락 벌림', 25]};
  for (const [k, v] of Object.entries(pose.values || {})) { const m = /^hand\.(left|right)\.(\w+)$/.exec(k); if (!m || !FK[m[2]]) continue;
    const lo = m[2] === 'spread' ? -10 : 0, hi = FK[m[2]][1]; if (v < lo - 4 || v > hi + 4) out.push([KO[m[1]] + '손 ' + FK[m[2]][0] + ': 범위 밖 (' + v + ', ' + lo + '~' + hi + ')', 'bad']); }
  if (out.length === 1 && ok) out.push(['관절 범위 문제 없음', 'good']);
  return {out, bad, c, sp, ok};
}
