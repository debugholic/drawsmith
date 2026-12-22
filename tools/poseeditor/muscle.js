// ---------- 근육·지방 층 (뼈 → 근육 → 살) ----------
// 근육 가닥은 양 끝이 관절에 붙어 그 관절을 따라감. 살은 쉬는 자세에서 가까운 가닥에 묶이고,
// 가닥이 줄면 축에서 멀어져 두꺼워지고 늘면 가까워져 얇아짐. 그 위를 고르게 편 뒤 쉬는 살결을 다시 얹고, 근육 사이 골과 지방층을 더함.
// 근육 자리·두께·지방 분포는 mesh.json의 muscle 자료에서만 옴.
let MUS = null, MUSC = 1, FAT = 1;
function musLoad(m) {
  if (!m) return null;
  const f = (s, T) => b64(s, T);
  const fq = (o, k) => o[k] ? f(o[k], Float32Array) : o[k + 'q'] ? Float32Array.from(f(o[k + 'q'].v, Int16Array), v => v * o[k + 'q'].q) : null;   // 16비트로 줄여 온 값
  const M = {names: m.names, rest: m.rest, thick: m.thick, its: m.its, n: m.n,
    EV: f(m.EV, Uint16Array), EK: f(m.EK, Uint16Array), EW: f(m.EW, Float32Array), ET: f(m.ET, Float32Array), EG: f(m.EG, Float32Array), ED: m.ED ? f(m.ED, Float32Array) : null,
    m: f(m.m, Float32Array), sheets: m.sheets.map(s => ({its: s.its, M: f(s.M, Float32Array)})), edge: {its: m.edge.its, M: f(m.edge.M, Float32Array)},
    E: f(m.E, Uint16Array), mush: {its: m.mush.its, nb: f(m.mush.nb, Uint16Array), D: f(m.mush.D, Float32Array)},
    domes: m.domes ? {d: m.domes.d, M: f(m.domes.M, Float32Array)} : null,
    lift: m.lift ? {d: m.lift.d, M: f(m.lift.M, Float32Array)} : null,
    round: m.round || null,
    bulk: m.bulk ? {its: m.bulk.its, vits: m.bulk.vits || 0, push: m.bulk.push || 0, side: m.bulk.side || null, vM: m.bulk.vM ? f(m.bulk.vM, Float32Array) : null, tune: m.bulk.tune ? {S: Float32Array.from(f(m.bulk.tune.S, Uint8Array), v => v / 100), P: Float32Array.from(f(m.bulk.tune.P, Uint8Array), v => v / 100), A: m.bulk.tune.A ? Float32Array.from(f(m.bulk.tune.A, Uint8Array), v => v / 100) : null} : null, taper: m.bulk.taper ? f(m.bulk.taper, Float32Array) : null, gain: m.bulk.gain ? f(m.bulk.gain, Float32Array) : null, polish: (m.bulk.polish || []).map(r => ({its: r.its, pro: !!r.pro, h: typeof r.h === 'number' ? r.h : 0.5, k: typeof r.k === 'number' ? r.k : 0.52, f: Array.isArray(r.f) ? r.f.map(Number) : null, M: Float32Array.from(f(r.M, Uint8Array), v => v / 255)})), relax: (m.bulk.relax || []).map(r => ({its: r.its, keep: r.keep, fill: r.fill || 0, M: f(r.M, Float32Array)})), seam: m.bulk.seam ? {I: f(m.bulk.seam.I, Uint16Array), H: f(m.bulk.seam.H, Float32Array), its: m.bulk.seam.its || 0, M: m.bulk.seam.M ? f(m.bulk.seam.M, Float32Array) : null} : null, R: m.bulk.R.map(r => ({name: r.name, I: f(r.I, Uint16Array), H: f(r.H, Float32Array), k: r.k, w: r.w, pf: r.pf || 0}))} : null,
    skin: m.skin ? {its: m.skin.its, D: f(m.skin.D, Float32Array), W: m.skin.W ? f(m.skin.W, Float32Array) : null} : null,
    groove: {d: m.groove.d, M: f(m.groove.M, Float32Array)},
    fat: {d: m.fat.d, M: f(m.fat.M, Float32Array), K: m.fat.K ? f(m.fat.K, Float32Array) : null, kd: m.fat.kd || 0, J: m.fat.J ? f(m.fat.J, Float32Array) : null, S: m.fat.S ? f(m.fat.S, Float32Array) : null, V: m.fat.V ? f(m.fat.V, Float32Array) : null, vd: m.fat.vd || 0, sag: m.fat.sag || 0, nav: m.fat.nav ? f(m.fat.nav, Float32Array) : null, W: m.fat.W ? f(m.fat.W, Float32Array) : null, U: m.fat.U ? f(m.fat.U, Float32Array) : null, B: m.fat.B ? f(m.fat.B, Float32Array) : null, bd: m.fat.bd || 0, wd: m.fat.wd || 0, Wl: m.fat.Wl ? f(m.fat.Wl, Float32Array) : null, steps: Array.isArray(m.fat.steps) ? m.fat.steps.filter(x => Array.isArray(x) && isFinite(+x[1])).map(x => [String(x[0]), +x[1]]) : []},
    EX: m.EX ? f(m.EX, Float32Array) : null, shapes: (m.shapes || []).map(sh => ({M: f(sh.M, Float32Array), F: sh.F ? f(sh.F, Float32Array) : sh.Fq ? Float32Array.from(f(sh.Fq, Int16Array), v => v * sh.q) : null, c: sh.c || 0, m: sh.m || 0, f: sh.f || 0, g: typeof sh.g === 'number' && isFinite(sh.g) ? sh.g : (sh.f || 0)})), base: m.base ? {D: f(m.base.D, Float32Array), c: m.base.c || 0, m: m.base.m || 0, f: m.base.f || 0} : null, bases: (m.bases || []).map(b => ({D: b.I ? musSpread(f(b.I, Uint16Array), f(b.D, Float32Array), f(m.m, Float32Array).length) : f(b.D, Float32Array), F: b.F ? f(b.F, Float32Array) : b.Fq ? Float32Array.from(f(b.Fq, Int16Array), v => v * b.q) : null, c: b.c || 0, m: b.m || 0, f: b.f || 0})), swell: m.swell ? {its: m.swell.its, M: f(m.swell.M, Float32Array), T: m.swell.T ? f(m.swell.T, Float32Array) : null, tg: m.swell.tg || 0, flat: m.swell.flat || 0, cov: m.swell.cov || 0} : null,
    tex: m.tex ? {F: m.tex.F, B: m.tex.B, A: f(m.tex.A, Float32Array), W: f(m.tex.W, Float32Array), S: m.tex.S || null, A2: m.tex.A2 ? f(m.tex.A2, Float32Array) : null, W2: m.tex.W2 ? f(m.tex.W2, Float32Array) : null, g: m.tex.g || 1, a: m.tex.a || 1, c: m.tex.c || 0, m: m.tex.m || 0, f: m.tex.f || 0, u: null} : null,
    fine: m.fine ? {n: m.fine.n, P: f(m.fine.P, Uint32Array), T: f(m.fine.T, Uint32Array), G: fq(m.fine, 'G'), D: fq(m.fine, 'D'), L: fq(m.fine, 'L')} : null,
    start: Array.isArray(m.start) && isFinite(+m.start[0]) && isFinite(+m.start[1]) ? [+m.start[0], +m.start[1]] : null,   // 처음 값: [근육량, 체지방] (없으면 화면의 기본값)
    vis: Array.isArray(m.vis) ? m.vis.filter(x => Array.isArray(x) && isFinite(+x[0]) && isFinite(+x[1])).map(x => [+x[0], +x[1]]) : null,   // 살이 근육을 가리는 정도 표 (musVis)
    pose: (m.pose || []).filter(ps => ps && (ps.D || ps.M) && Array.isArray(ps.deg)).map(ps => ({a: ps.a, b: ps.b, ref: ps.ref, M: ps.M ? f(ps.M, Float32Array) : null, its: ps.its || 10, keep: ps.keep === undefined ? 0.5 : +ps.keep, bone: typeof ps.bone === 'string' ? ps.bone : null, deg: [+ps.deg[0], +ps.deg[1]], c: ps.c || 0, m: ps.m || 0, axis: Array.isArray(ps.axis) && ps.axis.length === 3 ? ps.axis.map(Number) : null, D: ps.D ? f(ps.D, Float32Array) : null})),   // 자세를 따라 솟는 모양, 또는 자세를 따라 접힌 턱을 펴는 자리 M (musPose)
    builds: Array.isArray(m.builds) ? m.builds.filter(x => Array.isArray(x) && isFinite(+x[1]) && isFinite(+x[2])).map(x => [String(x[0]), +x[1], +x[2]]) : [],   // 체형 목록: [이름, 근육량, 체지방]
    ride: m.ride ? {its: m.ride.its, M: f(m.ride.M, Float32Array), sits: m.ride.sits || 0, S: m.ride.S ? f(m.ride.S, Float32Array) : null, bump: m.ride.bump ? f(m.ride.bump, Float32Array) : null} : null};
  M.strands = m.strands.map(s => ({...s, L0: norm(sub(s.bq || s.bp, s.aq || s.ap))}));   // aq·bq: 길이만 재는 점 (아래 muscleLayer 1)
  const n = MESH.count; M.deg = new Float32Array(n); for (let e = 0; e < M.E.length; e += 2) { M.deg[M.E[e]]++; M.deg[M.E[e + 1]]++; }
  M.tmp = new Float32Array(3 * n); M.acc = new Float32Array(3 * n); M.D = new Float32Array(3 * n); M.N = new Float32Array(3 * n); M.S = new Float32Array(3 * n);
  return M;
}
function musJoint(j) {   // 이 관절의 쉬는 자세 대비 돌림과 자리
  const i = IDX[j], r = MUS.rest[j], R = mm(S.W[i], tr(r.R)); return {P: S.P[i], R, p0: r.p};
}
// 가장자리 무게 평균으로 고르게 (self 0.5 + 이웃 평균 0.5) 또는 마스크 몫만큼 이웃 평균 쪽으로
function musSpread(I, D, n) { const o = new Float32Array(3 * n); for (let k = 0; k < I.length; k++) for (let c = 0; c < 3; c++) o[3*I[k]+c] = D[3*k+c]; return o; }   // 몇 점만 실어 온 값 (I: 정점 번호, D: 옮김) → 정점 전체
function musSmooth(X, its, mask) {
  const E = MUS.E, deg = MUS.deg, S_ = MUS.S, n = MESH.count;
  for (let it = 0; it < its; it++) {
    S_.fill(0);
    for (let e = 0; e < E.length; e += 2) { const a = 3 * E[e], b = 3 * E[e + 1]; S_[a] += X[b]; S_[a+1] += X[b+1]; S_[a+2] += X[b+2]; S_[b] += X[a]; S_[b+1] += X[a+1]; S_[b+2] += X[a+2]; }
    for (let i = 0; i < n; i++) { const d = deg[i] || 1, g = mask ? mask[i] : 0.5; if (!g) continue;
      for (let c = 0; c < 3; c++) { const k = 3 * i + c; X[k] += g * (S_[k] / d - X[k]); } }
  }
}
// 배꼽처럼 오목한 곳의 미는 방향: 오목 안은 둘레 법선을 이어 받은 방향으로 (법선대로 밀면 오목이 뒤집혀 솟고,
// 옮긴 값을 통째로 고르면 둘레의 둥근 굴곡이 빠져 배꼽 둘레에 납작한 판이 섬)
function musNavN(N) {
  const F = MUS.fat; if (!F || !F.nav) return N;
  const R = MUS.navN || (MUS.navN = new Float32Array(N.length)); R.set(N); musSmooth(R, 40, F.nav);
  for (let i = 0; i < R.length; i += 3) { const l = Math.hypot(R[i], R[i+1], R[i+2]) || 1; R[i] /= l; R[i+1] /= l; R[i+2] /= l; }
  return R;
}
// 배꼽 둘레를 넓게 덮는 무게 (지방 지도가 배꼽 자리에서 뾰족하게 솟아 둘레에 판이나 봉우리가 서지 않게 이 안에서 값을 고름)
function musNavB() {
  const F = MUS.fat, n = MESH.count; if (MUS.navB) return MUS.navB;
  const A = new Float32Array(3 * n); for (let i = 0; i < n; i++) A[3*i] = A[3*i+1] = A[3*i+2] = F.nav[i];
  musSmooth(A, NAV_FAT_SPREAD, null); let mx = 0; for (let i = 0; i < n; i++) mx = Math.max(mx, A[3*i]);
  const B = MUS.navB = new Float32Array(n); for (let i = 0; i < n; i++) B[i] = Math.min(1, 3 * A[3*i] / (mx || 1));
  return B;
}
// 살이 골짜기를 메울 자리 (값은 한 번에 이웃 평균 쪽으로 가는 몫): 얼굴·손·발은 뺌 (눈·입·손가락 사이가 메워지지 않게). 배꼽·젖꼭지 둘레도 뺌
function musCoverM() {
  if (MUS.coverM) return MUS.coverM; const n = MESH.count, C = MUS.coverM = new Float32Array(n), nb = MUS.fat.nav ? musNavB() : null, R = MUS.ride ? MUS.ride.M : null;
  for (let i = 0; i < n; i++) C[i] = /^(head|wrist|ankle)/.test(N[MESH.PJ[i]]) ? 0 : 0.5 * (1 - (nb ? nb[i] : 0)) * (1 - (R ? Math.min(1, R[i]) : 0));
  return C;
}
function musAreas(X, A) {   // 정점마다 둘레 세모들의 넓이 합
  A.fill(0); const I = MESH.I;
  for (let t = 0; t < I.length; t += 3) { const a = 3 * I[t], b = 3 * I[t+1], c = 3 * I[t+2];
    const ux = X[b] - X[a], uy = X[b+1] - X[a+1], uz = X[b+2] - X[a+2], vx = X[c] - X[a], vy = X[c+1] - X[a+1], vz = X[c+2] - X[a+2];
    const s = Math.hypot(uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx); A[I[t]] += s; A[I[t+1]] += s; A[I[t+2]] += s; }
  return A;
}
function musNormals(X, N) {
  N.fill(0); const I = MESH.I;
  for (let t = 0; t < I.length; t += 3) { const a = 3 * I[t], b = 3 * I[t+1], c = 3 * I[t+2];
    const ux = X[b] - X[a], uy = X[b+1] - X[a+1], uz = X[b+2] - X[a+2], vx = X[c] - X[a], vy = X[c+1] - X[a+1], vz = X[c+2] - X[a+2];
    const nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx;
    for (const p of [a, b, c]) { N[p] += nx; N[p+1] += ny; N[p+2] += nz; } }
  for (let i = 0; i < N.length; i += 3) { const l = Math.hypot(N[i], N[i+1], N[i+2]) || 1; N[i] /= l; N[i+1] /= l; N[i+2] /= l; }
}
// 체지방: 1이 기본 몸. 1보다 적으면 살이 얇아져 근육 사이 골이 드러남 (0.3에서 골 깊이 +3, 예전 체지방 1·선명도 2와 같음),
// 부피는 조금만 빠짐 (무릎처럼 원래 얇은 곳이 뼈만 남지 않게). 1보다 많으면 두꺼워지며 골을 메움.
const FAT_WRIST = 0.1;   // 손목·발목에 붙는 살의 몫 (팔다리 가운데를 1로)
const FAT_HIGH0 = 3.6, FAT_HIGH = 0.35;   // 체지방이 이 값을 넘으면 살이 더 빨리 붙음 (고도비만이 비만과 뚜렷이 다르게)
const VISC_EASE = 0.6;   // 내장 지방이 배를 미는 양: 체지방 1을 막 넘은 데서는 천천히 시작 (15%쯤에서 아랫배가 먼저 나오지 않게)
// 살이 근육을 가리는 정도를 읽을 때 쓰는 체지방 값: 근육 자료의 vis 표([[체지방, 가리는 값], ...], 마지막 점 뒤는 기울기 1)를 따름. 표가 없으면 그대로
function musVis(fe) { const T = MUS && MUS.vis; if (!T || !T.length) return fe; if (fe <= T[0][0]) return fe + T[0][1] - T[0][0];
  for (let i = 1; i < T.length; i++) if (fe <= T[i][0]) { const a = T[i-1], b = T[i]; return a[1] + (b[1] - a[1]) * (fe - a[0]) / (b[0] - a[0]); }
  const l = T[T.length - 1]; return fe + l[1] - l[0]; }
const GROOVE_PER_MASS = 0.35, GROOVE_COVER = 1.2, DOME_COVER = 0.9, SQUEEZE_MIN = 0.05, SQUEEZE_RAW = 4, SQUEEZE_MAX = 2.5, SQUEEZE_ITS = 60, SQUEEZE_DIR = 0.3, SQUEEZE_BELLY = 3, FAT_DIR_ITS = 80, FAT_DIR_T = 0.12, COVER_ITS = 25, COVER_FINE = 6, COVER_FULL = 0.6, COVER_PEAK = 0.6;   // 근육량 1마다 골이 깊어지는 몫 (근육량 5에서 한도 2.4) / 체지방 1을 넘는 몫이 골을 덮는 빠르기 (1.83에서 다 덮음) / 힘줄로 나뉜 칸을 덮는 빠르기 / 가장 눌린 자리가 이만큼도 안 눌렸으면 보지 않음, 눌린 몫을 잴 때의 한도와 두꺼워지는 한도(배), 눌린 몫을 둘레로 펴는 횟수, 이만큼 눌리면 배 살이 한 방향만 따름, 배 지도 값이 1/3을 넘으면 온전히 배로 봄 / 두꺼운 살을 얹는 방향을 펴는 횟수, 살이 이만큼 두꺼우면 편 방향만 따름 / 골짜기를 메울 때 견주는 면을 펴는 횟수, 그 가운데 잔 굴곡을 묻는 데 쓰는 횟수, 체지방 1을 이만큼 넘으면 다 메움, 솟은 자리가 깎이는 몫 (살은 골짜기를 메우고 봉우리도 조금 덮어 겉이 근육보다 매끈함)
const RIDE_PLATE_MU = 0.2, RIDE_PLATE_X = 2, RIDE_CORE_ITS = 80;   // 젖꼭지 한가운데는 몸 메시 결이 구겨져 있어 먼저 이웃 평균으로 메움 (얇은 판만으로는 오목이 남음)   // 젖꼭지 둘레 얇은 판 펴기: 한 번에 옮기는 몫, 횟수 배수
const SWELL_COVER0 = 0.3, SWELL_COVER1 = 1.6;   // 체지방이 이만큼 이하면 근육 윤곽 그대로, 이만큼 이상이면 다 덮음
const COVER_MASS = 0.5;   // 근육이 클수록 살이 근육 사이를 다 메우는 체지방이 늦어짐 (근육량 1마다 이 몫만큼): 근육이 큰 몸은 살이 붙어도 가슴·어깨 덩어리의 경계가 남음 (없으면 가슴이 둥근 봉우리로 뭉개짐)
const SHORT_MIN = 0.6;   // 가닥이 쉬는 길이의 이만큼보다 짧아져도 굵기는 이만큼일 때와 같음
const LEAN_GROOVE = 3 / 0.7, LEAN_SHRINK = 0.25, FAT_SMOOTH = 20, FAT_PER_MASS = 0.05, FAT_SPREAD0 = 1.5, FAT_SPREAD_MAX = 0.75, ABS_BASE = 2, WAIST_AT1 = 0.5, WAIST_MAX = 0.8, FAT_FILL_ITS = 120, VISC_NSMOOTH = 30, NAV_FAT_SPREAD = 12, NAV_FAT_ITS = 60;   // 근육량 1에도 복근 칸이 솟음 / 체지방 1에서도 허리가 조금 들어감   // 근육량 5·체지방 1 = 따로 쳤을 때 체지방 1.2
// 뼈를 따라 나눈 돌림(몸 파일 aim의 along)을 풀거나(sgn -1) 다시 돌림(+1). 살을 넓게 펴는 단계는 이웃 자리의 평균이라
// 한 뼈 안에 몰아 둔 비틀림을 팔 전체로 고르게 번지게 함 (위팔 가운데가 절반만 돌아 이두가 팔꿈치 굽는 쪽을 못 따라감).
// 그래서 펴기 전에 돌림을 풀고, 편 뒤 정해 둔 몫대로 다시 돌림. Ns: 함께 돌릴 법선들
function musRoll(V, sgn, Ns) {
  for (const z of MESH.rolled || []) { const ax = z.ax, pv = z.piv;
    for (let j = 0; j < z.I.length; j++) { const i = 3 * z.I[j], a = sgn * z.ang * z.F[j];
      const r = rodr(ax, a, [V[i] - pv[0], V[i+1] - pv[1], V[i+2] - pv[2]]); V[i] = pv[0] + r[0]; V[i+1] = pv[1] + r[1]; V[i+2] = pv[2] + r[2];
      for (const N of Ns || []) { const q = rodr(ax, a, [N[i], N[i+1], N[i+2]]); N[i] = q[0]; N[i+1] = q[1]; N[i+2] = q[2]; } } }
}
// 견갑골을 앞으로 내민 정도 [왼, 오른] (0~1): 몸통 앞 방향으로 쇄골→어깨가 얼마나 기울었나. 선 자세 0, 랫 스프레드 1 가까이
const PRO_0 = 0.1, PRO_1 = 0.4;
function musProtract() {
  const P = S.P, c = P[IDX['chest']], pv = P[IDX['pelvis']], cl = P[IDX['clavicle.left']], cr = P[IDX['clavicle.right']];
  if (!c || !pv || !cl || !cr) return [0, 0];
  const up = unit(sub(c, pv)), fwd = unit(cross(unit(sub(cl, cr)), up));
  return ['left', 'right'].map(sd => { const v = sub(P[IDX['shoulder.' + sd]], P[IDX['clavicle.' + sd]]), l = norm(v);
    return l ? Math.max(0, Math.min(1, (dot(v, fwd) / l - PRO_0) / (PRO_1 - PRO_0))) : 0; });
}
// 팔꿈치·무릎을 접으면 살을 넓게 펴는 단계들이 접힌 관을 둥글게 깎아 관절 둘레가 안쪽으로 빨려 듦 (아래팔이 반 토막 나고 팔이 바나나처럼 휨).
// 접힌 각만큼 그 관절 둘레는 펴는 몫을 줄여 뼈가 옮긴 살을 그대로 둠. [위 관절, 접히는 관절, 아래 관절]: 둘레는 위·아래 뼈 몫(PJ)의 살 가운데
// 지금 관절에서 짧은 쪽 뼈 길이의 FOLD_R배 안쪽. 각이 FOLD_DEG[0]에서 [1]로 갈 때 0에서 FOLD_CUT까지 줄임
const FOLD_JOINTS = [['shoulder', 'elbow', 'wrist'], ['hip', 'knee', 'ankle']], FOLD_DEG = [20, 90], FOLD_CUT = 1, FOLD_R = 0.8;
// 근육끼리 밀어내기: 크게 부푼 근육은 바깥으로만이 아니라 옆으로도 퍼져, 덜 부푼 이웃 쪽으로 살이 미끄러짐 (근육 사이 골도 정점에 실려 함께 옮겨 감).
// 부푼 높이가 살 위에서 낮아지는 쪽으로, 비탈이 가파른 만큼 옮김. V: 부풀기 전 살, W: 부푸는 몫 (여기에 더함), N: 법선, amt: 비탈 1마다 옮기는 거리
const PUSH_ITS = 8, PUSH_MAX = 0.06;
function musPush(V, W, N, amt, TP) {
  const M = MUS, n = MESH.count, E = M.E, H = M.pH || (M.pH = new Float32Array(3 * n)), G = M.pG || (M.pG = new Float32Array(3 * n)), L = M.pL || (M.pL = new Float32Array(n)), C = musCoverM();   // C: 얼굴·손·발·젖꼭지·배꼽 둘레는 안 밂
  for (let i = 0; i < n; i++) H[3*i] = H[3*i+1] = H[3*i+2] = W[3*i] * N[3*i] + W[3*i+1] * N[3*i+1] + W[3*i+2] * N[3*i+2];
  G.fill(0); L.fill(0);
  for (let e = 0; e < E.length; e += 2) { const a = E[e], b = E[e+1], dx = V[3*b] - V[3*a], dy = V[3*b+1] - V[3*a+1], dz = V[3*b+2] - V[3*a+2], l2 = dx*dx + dy*dy + dz*dz; if (!(l2 > 0)) continue;
    const g = (H[3*b] - H[3*a]) / l2; for (const p of [a, b]) { G[3*p] -= g * dx; G[3*p+1] -= g * dy; G[3*p+2] -= g * dz; L[p]++; } }
  for (let i = 0; i < n; i++) { const p = 3 * i, q = L[i] ? 2 / L[i] * amt * 2 * C[i] * (TP ? TP[i] : 1) : 0; let x = q * G[p], y = q * G[p+1], z = q * G[p+2]; const d = x * N[p] + y * N[p+1] + z * N[p+2]; x -= d * N[p]; y -= d * N[p+1]; z -= d * N[p+2];
    const l = Math.hypot(x, y, z), c = l > 0 ? PUSH_MAX * Math.tanh(l / PUSH_MAX) / l : 0; G[p] = c * x; G[p+1] = c * y; G[p+2] = c * z; }
  musSmooth(G, PUSH_ITS, null);   // 이웃 점끼리 엇갈려 접히지 않게 고르게
  for (let i = 0; i < n; i++) { const c = 2 * C[i] * (TP ? TP[i] : 1); W[3*i] += c * G[3*i]; W[3*i+1] += c * G[3*i+1]; W[3*i+2] += c * G[3*i+2]; }
}
function musFoldW(W0, V) {   // W0: 원래 몫 (없으면 1), V: 지금 자세의 살. 접힌 관절이 없으면 W0 그대로
  const M = MUS, n = MESH.count;
  if (!M.fold) { M.fold = [];
    for (const [a, b, c] of FOLD_JOINTS) for (const sd of ['left', 'right']) { const ja = a + '.' + sd, jb = b + '.' + sd, jc = c + '.' + sd; if (!M.rest[ja] || !M.rest[jb] || !M.rest[jc]) continue;
      const pa = M.rest[ja].p, pb = M.rest[jb].p, pc = M.rest[jc].p, ka = IDX[ja], kb = IDX[jb], I = [];
      for (let i = 0; i < n; i++) if (MESH.PJ[i] === ka || MESH.PJ[i] === kb) I.push(i);
      M.fold.push({ja, jb, jc, r: FOLD_R * Math.min(norm(sub(pb, pa)), norm(sub(pc, pb))), I: Int32Array.from(I)}); }
    M.foldW = new Float32Array(n); }
  const Wf = M.foldW; let on = false; if (W0) Wf.set(W0); else Wf.fill(1);
  for (const z of M.fold) { const A = S.P[IDX[z.ja]], B = S.P[IDX[z.jb]], C = S.P[IDX[z.jc]], u = sub(B, A), v = sub(C, B), l = norm(u) * norm(v); if (!l) continue;
    const ang = Math.acos(Math.max(-1, Math.min(1, dot(u, v) / l))) * 180 / Math.PI, t = Math.max(0, Math.min(1, (ang - FOLD_DEG[0]) / (FOLD_DEG[1] - FOLD_DEG[0]))), f = FOLD_CUT * t * t * (3 - 2 * t);
    if (!f) continue; on = true;
    for (const i of z.I) { const d = Math.hypot(V[3*i] - B[0], V[3*i+1] - B[1], V[3*i+2] - B[2]), q = Math.max(0, 1 - d / z.r); if (q > 0) Wf[i] *= 1 - f * q * q * (3 - 2 * q); } }
  return on ? Wf : W0;
}
function musMush(V, P) { musRoll(V, -1); musMush0(V, P); musRoll(V, 1, P ? [MUS.N] : [MUS.N, MUS.Ns]); }
function musMush0(V, P) {   // P: {its, D} 펴는 횟수와 쉬는 살결 (없으면 근육 뒤 다듬기 몫)
  const M = MUS, n = MESH.count, Sm = M.tmp, its = P ? P.its : M.mush.its; Sm.set(V); musSmooth(Sm, its, null); musNormals(Sm, M.N);
  const nb = M.mush.nb, MD = P ? P.D : M.mush.D, N = M.N; if (!P) (M.Ns || (M.Ns = new Float32Array(3 * n))).set(N);   // 편 면의 법선: 골·지방·굴곡은 이 방향으로
  for (let i = 0; i < n; i++) {
    const p = 3 * i, q = 3 * nb[i], nx = N[p], ny = N[p+1], nz = N[p+2];
    let tx = Sm[q] - Sm[p], ty = Sm[q+1] - Sm[p+1], tz = Sm[q+2] - Sm[p+2]; const dn = tx*nx + ty*ny + tz*nz; tx -= dn*nx; ty -= dn*ny; tz -= dn*nz;
    const tl = Math.hypot(tx, ty, tz) || 1; tx /= tl; ty /= tl; tz /= tl; const bx = ny*tz - nz*ty, by = nz*tx - nx*tz, bz = nx*ty - ny*tx;
    const d0 = MD[p], d1 = MD[p+1], d2 = MD[p+2];
    V[p] = Sm[p] + d0*tx + d1*bx + d2*nx; V[p+1] = Sm[p+1] + d0*ty + d1*by + d2*ny; V[p+2] = Sm[p+2] + d0*tz + d1*bz + d2*nz;
  }
}
// 자세를 따라 솟는 모양: 뼈 a→b의 방향이 쉬는 자세의 방향(axis가 있으면 그 축)에서 벗어난 각(ref 관절 틀에서 잼)이 deg[0]에서 deg[1]로 갈 때 0에서 1로 켜짐.
// a·b·ref 대신 bone(몸 메시 뼈 이름)을 주면 그 뼈가 부모 뼈에 대해 돈 각으로 켜지고 D는 그 뼈를 따라 돎 (굽힌 손가락 마디 등).
// 켜진 만큼 D(쉬는 자세의 ref 관절 틀에서 본 옮김)를 ref 관절을 따라 돌려 더함. 세기는 c + m × (근육량 − 1), 0 아래로는 안 감.
// 뼈대만으로는 안 나오는 움직임에 씀 (팔을 벌리면 어깨뼈가 돌아 광배근이 옆으로 펼쳐지는 것 등).
function musPose(V) {
  const n = MESH.count;
  for (const ps of MUS.pose) { const g = ps.c + ps.m * (MUSC - 1); if (!(g > 0)) continue; let ang, R;
    if (ps.bone) {   // 몸 메시 뼈(손가락 마디 등)가 부모 뼈에 대해 쉬는 메시에서 돈 각. D는 그 뼈를 따라 돎
      const T = MESH.boneT; if (ps.bk === undefined) ps.bk = MESH.bones.findIndex(x => x.name === ps.bone); if (!T || ps.bk < 0) continue;
      const X = T[ps.bk + 1], Xp = T[MESH.bones[ps.bk].parent]; if (!X || !Xp) continue; const Rr = mm(X.R, tr(Xp.R)); R = X.R;
      ang = Math.acos(Math.max(-1, Math.min(1, (Rr[0][0] + Rr[1][1] + Rr[2][2] - 1) / 2))) * 180 / Math.PI;
    } else { if (IDX[ps.a] === undefined || IDX[ps.b] === undefined || IDX[ps.ref] === undefined) continue;
      const A = musJoint(ps.a), B = musJoint(ps.b); R = musJoint(ps.ref).R; const d0 = ps.axis || sub(B.p0, A.p0), d1 = mv(tr(R), sub(B.P, A.P)), l0 = norm(d0), l1 = norm(d1); if (!l0 || !l1) continue;
      ang = Math.acos(Math.max(-1, Math.min(1, dot(d0, d1) / (l0 * l1)))) * 180 / Math.PI; }
    const t = Math.max(0, Math.min(1, (ang - ps.deg[0]) / ((ps.deg[1] - ps.deg[0]) || 1))), w = g * t * t * (3 - 2 * t); if (!w) continue;
    if (ps.M) {   // 마디가 크게 돌아 살이 겹쳐 턱이 서는 자리: 각을 따라 그 자리만 폄 (keep 1이면 부피 그대로, 0이면 그냥 고름)
      const A = ps.sA || (ps.sA = new Float32Array(n)), B = ps.sB || (ps.sB = new Float32Array(n)), Mk = ps.M;
      for (let i = 0; i < n; i++) { A[i] = 0.5 * w * Mk[i]; B[i] = -0.53 * ps.keep * w * Mk[i]; }
      for (let it = 0; it < ps.its; it++) { musSmooth(V, 1, A); if (ps.keep) musSmooth(V, 1, B); }
      continue; }
    const D = ps.D; for (let i = 0; i < n; i++) { const x = D[3*i], y = D[3*i+1], z = D[3*i+2]; if (!x && !y && !z) continue; const d = mv(R, [x, y, z]); V[3*i] += w * d[0]; V[3*i+1] += w * d[1]; V[3*i+2] += w * d[2]; } }
}
function muscleLayer(V) {   // V: 뼈로 옮긴 살 (제자리에서 고침)
  const FE = FAT + FAT_PER_MASS * Math.max(0, MUSC - 1), FV = musVis(FE);   // 근육이 커지면 그 위 살·지방층도 함께 두꺼워짐 (같은 체지방 값이 근육량과 상관없이 같은 몸 상태)
  if (!MUS) return V;
  const n = MESH.count, M = MUS, acc = M.acc, D = M.D; acc.fill(0);
  // 뼈로 옮긴 살이 눌린 몫 (쉬는 자세 넓이 / 지금 넓이): 숙인 배처럼 살이 위아래로 눌린 자리는 그만큼 두꺼워져야 부피가 그대로임 (아래 7)
  //    배(내장 지방 지도가 있는 자리)에서만 봄: 겨드랑이·사타구니·굽힌 팔꿈치 안쪽도 넓이가 줄지만, 거기까지 두껍게 하면 접힌 자리가 더 파묻힘
  const BV = M.fat && M.fat.V;
  if (FE > 1 && BV) { const A0 = M.rA || (M.rA = musAreas(restEval().V, new Float32Array(n))), A1 = musAreas(V, M.cA || (M.cA = new Float32Array(n))), Q = M.sq || (M.sq = new Float32Array(3 * n));
    let top = 0; for (let i = 0; i < n; i++) { const q = Q[3*i] = Q[3*i+1] = Q[3*i+2] = 1 + Math.min(1, SQUEEZE_BELLY * BV[i]) * (Math.min(SQUEEZE_RAW, A0[i] / Math.max(A1[i], 1e-9)) - 1); if (q > top) top = q; }
    M.sqOn = top > 1 + SQUEEZE_MIN; if (M.sqOn) musSmooth(Q, SQUEEZE_ITS, null); } else M.sqOn = false;   // 눌린 데가 없으면 (허리를 안 굽힌 자세) 펴는 일을 건너뜀   // 접힌 금에 몰린 값을 배 전체로 넓게 폄 (금에서만 두꺼워지면 살이 챙처럼 뾰족하게 나옴)
  // 0. 피부 정리: 뼈가 끌고 온 살을 넓게 편 뒤 쉬는 자세의 살결을 다시 얹음. 관절 둘레 찌그러짐·꺼짐(자세 탓)을 근육·살 층보다 먼저 없앰
  // 몫 W가 있으면 점마다 그 몫만큼만 (손가락처럼 가는 부위는 넓게 펴면 납작해져서 뺌)
  if (M.skin) { const W = musFoldW(M.skin.W, V), B0 = W ? (M.skin.B || (M.skin.B = new Float32Array(3 * n))) : null; if (W) B0.set(V); musMush(V, M.skin);
    if (W) for (let i = 0; i < n; i++) { const w = W[i]; if (w < 1) for (let k = 3 * i; k < 3 * i + 3; k++) V[k] = B0[k] + w * (V[k] - B0[k]); } }
  const V0 = M.ride ? (M.V0 || (M.V0 = new Float32Array(3 * n))) : null; if (V0) V0.set(V);
  // 1. 가닥마다 지금 양 끝
  const SS = M.strands.map(s => {
    const A = musJoint(s.a), B = musJoint(s.b), o = add(A.P, mv(A.R, sub(s.ap, A.p0))), e = add(B.P, mv(B.R, sub(s.bp, B.p0)));
    // 길이는 가닥 양 끝 사이가 기본. 근육 자료가 길이만 재는 점(aq·bq, 같은 관절에 붙음)을 따로 줄 수 있음: 가닥 끝은 살을 묶으려고 관절 바로 앞에 두지만
    // 실제 힘줄은 관절을 지나 다음 뼈에 붙어, 관절을 굽히면 그보다 훨씬 많이 짧아짐 (팔꿈치를 굽힐 때 이두가 솟음)
    const lo = s.aq ? add(A.P, mv(A.R, sub(s.aq, A.p0))) : o, le = s.bq ? add(B.P, mv(B.R, sub(s.bq, B.p0))) : e;
    const ab = sub(e, o), L = norm(ab), a = mul(ab, 1 / L), kk = Math.max(s.kmin || SHORT_MIN, norm(sub(le, lo)) / s.L0);   // 아주 짧아져도 더는 굵어지지 않음. 근육 자료가 가닥마다 한도(kmin)를 줄 수 있음 (팔을 들면 어깨 근육이 한가운데만 뾰족 솟지 않게)
    // 짧아질 때 두꺼워지는 빠르기(kx)와 한도(kmax)도 가닥마다 줄 수 있음 (힘주면 봉긋 솟는 근육)
    return {o, a, kk, sv: 1 + s.vol * (Math.pow(kk, -0.5) - 1), kf: Math.min(s.kmax || 1.3, Math.max(s.kthin || 0.3, Math.pow(kk, -(s.kx || 1.5))))};   // kthin: 늘어날 때 얇아지는 한도 (가닥마다 줄 수 있음. 팔꿈치를 굽히면 삼두가 늘어나 팔이 가늘어지지 않게)
  });
  // 2. 살을 가닥에 맞춰 옮기고 근육 두께를 더함
  // 근육량 1을 넘는 몫은 근육마다 정한 비율(EX)로 근육 전체를 고르게 부풀림 (아래 5). 결의 굴곡은 근육량 1의 두께로만.
  const grow = M.EX && MUSC > 1, th = M.thick * (grow ? 1 : MUSC), bul = M.tmp; bul.fill(0);
  const Sw = M.Sw || (M.Sw = new Float32Array(n)); Sw.fill(0);
  // 근육 두께를 가닥 축에서 살까지의 방향으로만 얹으면, 팔을 벌리거나 뒤로 젖혀 가닥 축이 살 아래로 비껴갈 때
  // 대흉근 아래쪽 두께가 몸 안으로 들어가고 위쪽만 솟아 가슴이 턱처럼 무너짐. 그래서 살 법선도 함께 봄.
  const VN = M.VN || (M.VN = new Float32Array(3 * n)); musNormals(V, VN);
  for (let e = 0; e < M.n; e++) {
    const vi = M.EV[e], g = SS[M.EK[e]], t = M.ET[e], w = M.EW[e];
    // 뼈로 옮긴 살을 지금 가닥 축에 수선으로 내려, 축에서 떨어진 몫만 늘이고 줄임.
    // 쉬는 자세에서 잰 결을 관절 돌림으로 다시 돌려 얹으면 크게 비튼 팔에서 결이 꼬여 팔이 끈처럼 가늘어짐.
    const p = [V[3*vi], V[3*vi+1], V[3*vi+2]], ft = add(g.o, mul(g.a, dot(sub(p, g.o), g.a))), rr = sub(p, ft);
    const sc = 1 + (g.sv - 1) * Math.sin(Math.PI * t);
    for (let c = 0; c < 3; c++) acc[3*vi+c] += w * (ft[c] + sc * rr[c]);
    // 가닥 축 방향이 살 법선과 맞으면(팔다리) 그대로, 어긋날수록 법선 쪽으로
    const rl = norm(rr) || 1, nx = VN[3*vi], ny = VN[3*vi+1], nz = VN[3*vi+2], cs = (rr[0]*nx + rr[1]*ny + rr[2]*nz) / rl;
    const s = Math.min(1, Math.max(0, (0.9 - cs) / 0.5)), dx = (1-s)*rr[0]/rl + s*nx, dy = (1-s)*rr[1]/rl + s*ny, dz = (1-s)*rr[2]/rl + s*nz;
    const bw = M.EG[e] * g.kf * th / (Math.hypot(dx, dy, dz) || 1);
    bul[3*vi] += bw * dx; bul[3*vi+1] += bw * dy; bul[3*vi+2] += bw * dz;
    if (grow) Sw[vi] += M.EG[e] * g.kf * M.EX[e] * M.thick;
  }
  // 3. 근육이 옮긴 몫(D)만 고르게 펴서 뼈 살 위에 더함
  for (let i = 0; i < n; i++) { const m = M.m[i]; for (let c = 0; c < 3; c++) { const k = 3*i+c; D[k] = (acc[k] - V[k]) * m + bul[k]; } }
  musSmooth(D, M.its, null);
  for (const sh of M.sheets) musSmooth(D, sh.its, sh.M);   // 넓은 근육은 한 판으로
  musSmooth(D, M.edge.its, M.edge.M);                     // 근육 사이 경계
  for (let k = 0; k < 3 * n; k++) V[k] += D[k];
  { const Wm = musFoldW(null, V), B1 = Wm ? (M.B1 || (M.B1 = new Float32Array(3 * n))) : null; if (B1) B1.set(V);
    musMush(V);   // 살 전체를 고르게 펴고 쉬는 살결을 다시 얹음 (접힌 관절 둘레는 덜 폄)
    if (B1) for (let i = 0; i < n; i++) { const w = Wm[i]; if (w < 1) for (let k = 3 * i; k < 3 * i + 3; k++) V[k] = B1[k] + w * (V[k] - B1[k]); } }
  // 5. 근육이 불어난 몫: 근육 하나가 통째로 고르게 커지게 넓게 펴서 법선 쪽으로 (솟은 곳만 더 솟지 않게).
  //    근육 위 살·지방층도 함께 두꺼워짐: 뼈에서 살까지의 두께(T)에 비례해 몸 전체가 고르게 (근육 자리만 부풀어 늘린 듯 보이지 않게)
  const BK = M.bulk || null;
  if (grow) { const W = M.Ws || (M.Ws = new Float32Array(3 * n));
    if (BK) {   // 근육 칸마다 둥근 부피 (가장자리 0, 가운데 가장 두꺼움) × 그 칸 가닥들이 줄고 는 만큼(kf)
      const Bk = M.bk || (M.bk = new Float32Array(n)); Bk.fill(0);
      const pro = musProtract(), own = BK.side && BK.vM ? (M.bkOwn || (M.bkOwn = new Float32Array(n))) : null; if (own) own.fill(0);
      for (const r of BK.R) { let kf = 1; if (r.k.length) { kf = 0; for (let j = 0; j < r.k.length; j++) kf += r.w[j] * SS[r.k[j]].kf; }
        kf = Math.max(1, kf);
        if (r.pf) kf *= 1 + r.pf * pro[r.name.endsWith('.R') ? 1 : 0];   // 견갑골을 앞으로 내밀면 (랫 스프레드) 그 근육이 옆으로 퍼짐
        const To = own && r.name.slice(0, -2) === BK.side.name ? own : Bk; for (let j = 0; j < r.I.length; j++) To[r.I[j]] += r.H[j] * kf; }
      for (let i = 0; i < n; i++) W[3*i] = W[3*i+1] = W[3*i+2] = Bk[i]; musSmooth(W, BK.its, null);
      if (own) { const Q = M.tmp; for (let i = 0; i < n; i++) Q[3*i] = Q[3*i+1] = Q[3*i+2] = own[i]; musSmooth(Q, BK.its, BK.vM); for (let k3 = 0; k3 < 3 * n; k3++) W[k3] += Q[k3]; }   // 넓은 등 근육은 제 자리(vM) 안에서만 고르게 폄: 앞쪽 옆구리 근육으로 번지면 앞뒤 경계가 사라짐
    } else { for (let i = 0; i < n; i++) W[3*i] = W[3*i+1] = W[3*i+2] = Sw[i]; musSmooth(W, M.swell ? M.swell.its : 20, null); }
    // 메시가 촘촘한 곳(젖꼭지 둘레 고리)은 이웃 횟수로 펴면 둘레보다 덜 퍼져 봉우리로 남음 (근육량을 올리면 원뿔처럼 솟음): 작은 생김새 자리는 둘레 값으로 메움
    if (M.ride && M.swell && M.swell.flat) musSmooth(W, M.swell.flat, M.ride.M);
    // 살이 근육을 덮음: 살이 두꺼우면 근육 모양을 넓게 뭉개고, 얇을수록 근육 하나하나의 윤곽이 드러남
    if (M.swell && M.swell.cov) { const Wa = M.Wa || (M.Wa = new Float32Array(3 * n)); Wa.set(W); musSmooth(W, M.swell.cov, null);
      const c = Math.max(0, Math.min(1, (FE - SWELL_COVER0) / (SWELL_COVER1 - SWELL_COVER0)));
      for (let k3 = 0; k3 < 3 * n; k3++) W[k3] = Wa[k3] + c * (W[k3] - Wa[k3]); }
    const K = M.swell && !BK ? M.swell.M : null, T = M.swell ? M.swell.T : null, tg = M.swell ? M.swell.tg : 0, N = musNavN(M.Ns), k = MUSC - 1;
    const TP = BK ? BK.taper : null;   // 손목·발목으로 갈수록 힘살이 힘줄로 가늘어짐: 부푸는 몫을 줄임 (안 줄이면 아래팔이 소매처럼 손목에서 뚝 끊김)
    for (let i = 0; i < n; i++) { const s = k * (W[3*i] * (K ? K[i] : 1) + (T ? tg * T[i] : 0)) * (TP ? TP[i] : 1) * (BK && BK.gain ? BK.gain[i] : 1); W[3*i] = s * N[3*i]; W[3*i+1] = s * N[3*i+1]; W[3*i+2] = s * N[3*i+2]; }
    // 견갑골을 내밀수록 (랫 스프레드) 옆으로 퍼지는 근육(pf)은 뒤로 솟는 몫을 옆으로 돌림 (base: 내밀지 않아도 늘 돌리는 몫): 등이 굽은 듯 혹처럼 나오지 않고 양옆으로 벌어지게
    if (BK && BK.side) { const pr = musProtract().map(v => Math.max(v, BK.side.base || 0)), c0 = S.P[IDX['chest']], p0 = S.P[IDX['pelvis']], cl = S.P[IDX['clavicle.left']], cr = S.P[IDX['clavicle.right']];
      if (pr[0] + pr[1] > 0) { const lat = unit(sub(cl, cr)), bw = mul(unit(cross(lat, unit(sub(c0, p0)))), -1);
        for (const r of BK.R) { if (!r.pf || r.name.slice(0, -2) !== BK.side.name) continue; const q = r.name.endsWith('.R') ? 1 : 0, sg = q ? -1 : 1; if (!pr[q]) continue;
          for (let j = 0; j < r.I.length; j++) { const p = 3 * r.I[j], c = Math.max(0, W[p] * bw[0] + W[p+1] * bw[1] + W[p+2] * bw[2]) * BK.side.cut * pr[q]; for (let k3 = 0; k3 < 3; k3++) W[p+k3] += c * (BK.side.out * sg * lat[k3] - bw[k3]); } } } }
    if (BK && BK.vits) {   // 옆으로 퍼지는 근육(pf) 둘레만 부피 방향도 고르게 (겨드랑이처럼 살이 꺾인 자리에서 부피가 턱지거나 지느러미처럼 갈라지지 않게). 다른 근육은 모양 그대로
      if (!M.bkMask) { const t = new Float32Array(3 * n); let mx = 0;
        for (const r of BK.R) if (r.pf) for (let j = 0; j < r.I.length; j++) t[3 * r.I[j]] += r.H[j];
        for (let i = 0; i < n; i++) mx = Math.max(mx, t[3 * i]);
        for (let i = 0; i < n; i++) t[3*i] = t[3*i+1] = t[3*i+2] = mx ? Math.min(1, t[3 * i] / (0.25 * mx)) : 0;
        musSmooth(t, 10, null); M.bkMask = new Float32Array(n); for (let i = 0; i < n; i++) M.bkMask[i] = 0.5 * Math.min(1, 2 * t[3 * i]); }
      musSmooth(W, BK.vits, BK.vM || M.bkMask); }
    // 정점마다 부피를 줄이고 늘리는 배수 (고르게 펴는 단계를 다 지난 뒤라 근육 사이 골이 뭉개지지 않음). S: 견갑골을 안 내민 자세, P: 다 내민 자세 (랫 스프레드), 사이는 섞음
    if (BK && BK.tune) { const pr = musProtract(), c0 = S.P[IDX['chest']], lx = unit(sub(S.P[IDX['clavicle.left']], S.P[IDX['clavicle.right']])), TS = BK.tune.S, TQ = BK.tune.P;
      // A: 부피가 미는 방향에서 몸통 길이 방향 몫을 뺄 자리. 등을 젖히면 위아래 살이 서로 마주 보고 부풀어 한 줄로 모이며 가로 금이 서므로, 그 자리는 뒤와 옆으로만 밂 (민 길이는 그대로)
      const TA = BK.tune.A, ax = unit(sub(c0, S.P[IDX['pelvis']])); if (TA) for (let i = 0; i < n; i++) { if (!TA[i]) continue; const p = 3 * i, l0 = Math.hypot(W[p], W[p+1], W[p+2]); if (l0 < 1e-7) continue; const v = (W[p] * ax[0] + W[p+1] * ax[1] + W[p+2] * ax[2]) * TA[i]; W[p] -= v * ax[0]; W[p+1] -= v * ax[1]; W[p+2] -= v * ax[2]; const l1 = Math.hypot(W[p], W[p+1], W[p+2]), s = Math.min(1.5, l0 / (l1 || 1)); W[p] *= s; W[p+1] *= s; W[p+2] *= s; }
      for (let i = 0; i < n; i++) { if (TS[i] === 1 && TQ[i] === 1) continue; const p = 3 * i, h = Math.max(0, Math.min(1, 0.5 + 2 * ((V[p] - c0[0]) * lx[0] + (V[p+1] - c0[1]) * lx[1] + (V[p+2] - c0[2]) * lx[2]))), q = h * pr[0] + (1 - h) * pr[1], t = TS[i] + (TQ[i] - TS[i]) * q; W[p] *= t; W[p+1] *= t; W[p+2] *= t; } }
    // 이웃한 근육 칸 사이를 잇는 두께: 칸마다 가장자리 두께가 0이라 근육량이 늘면 칸 사이에 턱이 남음. 고르게 펴는 단계를 다 지난 뒤에 더해야 그대로 남음
    if (BK && BK.seam) { const {I, H} = BK.seam; for (let j = 0; j < I.length; j++) { const p = 3 * I[j], s = k * H[j]; W[p] += s * N[p]; W[p+1] += s * N[p+1]; W[p+2] += s * N[p+2]; } }
    if (BK && BK.push) musPush(V, W, N, BK.push, TP);
    for (let k3 = 0; k3 < 3 * n; k3++) V[k3] += W[k3];
    // 이웃한 두 근육이 저마다 부풀어 사이가 깊은 금으로 갈라지는 자리 (대흉근과 앞 삼각근 등): 부푼 뒤에 그 둘레만 펴서 한 덩어리로 잇음. keep: 부피를 되돌리는 몫 (1이면 잔결만, 0이면 넓게 메움)
    if (BK) for (const rx of BK.relax) { const A = rx.A || (rx.A = new Float32Array(n)), B = rx.B || (rx.B = new Float32Array(n)), g = Math.min(1, k / 1.5); for (let i = 0; i < n; i++) { A[i] = 0.5 * g * rx.M[i]; B[i] = -0.51 * rx.keep * g * rx.M[i]; }
      const V0 = rx.fill ? (M.rxV || (M.rxV = new Float32Array(3 * n))) : null; if (V0) V0.set(V);
      for (let it = 0; it < rx.its; it++) { musSmooth(V, 1, A); if (rx.keep) musSmooth(V, 1, B); }
      if (V0) { musNormals(V, M.VN); const Nr = M.VN; for (let i = 0; i < n; i++) { if (!rx.M[i]) continue; const p = 3 * i, x = V[p] - V0[p], y = V[p+1] - V0[p+1], z = V[p+2] - V0[p+2], d = rx.fill * Math.max(0, x * Nr[p] + y * Nr[p+1] + z * Nr[p+2]);   // fill: 패인 자리만 밖으로 채움. 솟은 자리는 깎지 않아 부푼 크기가 그대로 남음
        V[p] = V0[p] + d * Nr[p]; V[p+1] = V0[p+1] + d * Nr[p+1]; V[p+2] = V0[p+2] + d * Nr[p+2]; } } }
    // 자세 때문에 눌린 살 위에 부피가 얹히면 결이 겹쳐 잔주름이 섬: 이은 자리(M)만 살짝 폄. 근육 사이 골은 이 뒤에 얹혀 그대로
    if (BK && BK.seam && BK.seam.its && BK.seam.M) { const sm = BK.seam, A = sm.A || (sm.A = new Float32Array(n)), B = sm.B || (sm.B = new Float32Array(n)), g = Math.min(1, k / 2); for (let i = 0; i < n; i++) { A[i] = 0.5 * g * sm.M[i]; B[i] = -0.51 * g * sm.M[i]; }
      for (let it = 0; it < sm.its; it++) { musSmooth(V, 1, A); musSmooth(V, 1, B); } } }   // 폈다가 되밀어 잔결만 없애고 넓은 부피는 남김
  // 5b. 힘줄로 나뉜 칸마다 따로 솟음 (복직근 등): 근육량이 늘수록, 살이 얇을수록 또렷 (두꺼운 살은 덮음)
  if (M.tex && M.tex.u) M.tex.u.musTexK.value = Math.max(0, Math.min(1, M.tex.c + M.tex.m * (MUSC - 1) + M.tex.f * (1 - FV)));
  M.fs0 = 0; M.fgd = 0; M.fsh = null; M.fcov = 0;   // 잘게 나눈 자리(musFine)가 같은 칸 높이·골 깊이·모양 지도 무게를 쓰게
  if (M.domes) { const Dm = M.domes.M, N = M.Ns, s0 = M.domes.d * (Math.max(ABS_BASE * Math.min(1, MUSC), Math.min(MUSC - 1, 2) + 0.5 * ABS_BASE) + 0.3 * Math.max(0, MUSC - 3)) * Math.max(0, Math.min(1.3, 1 + DOME_COVER * (1 - FV)));   // 근육량 3 넘으면 천천히 (칸이 혹처럼 튀지 않게). 살이 붙으면 칸이 묻힘 (체지방 2.1에서 다 묻힘: 살찐 배에 칸이 혹처럼 남지 않게)
    M.fs0 = Math.max(0, s0);
    if (s0 > 0) for (let i = 0; i < n; i++) { const s = s0 * Dm[i]; if (!s) continue; V[3*i] += s * N[3*i]; V[3*i+1] += s * N[3*i+1]; V[3*i+2] += s * N[3*i+2]; } }
  // 5c. 근육 덩어리를 그 모양대로 더 두툼하게 (가닥 두께만으로는 매끈히 펴는 단계에서 번져 둥근 공처럼 되는 자리, 대흉근 등): 근육량 1을 넘는 몫에 비례, 두꺼운 살은 조금 덮음
  M.fl0 = 0;
  if (M.lift) { const Lm = M.lift.M, N = M.Ns, s0 = M.lift.d * Math.max(0, Math.min(MUSC - 1, 2 + 0.3 * (MUSC - 3))) * Math.max(0.3, Math.min(1.2, 1.4 - 0.4 * FE));   // 근육량 1에서는 그대로, 근육이 붙을수록
    M.fl0 = Math.max(0, s0);
    if (s0 > 0) for (let i = 0; i < n; i++) { const s = s0 * Lm[i]; if (!s) continue; V[3*i] += s * N[3*i]; V[3*i+1] += s * N[3*i+1]; V[3*i+2] += s * N[3*i+2]; } }
  // 6. 근육 사이 골 (근육 많고 지방 적을수록 깊게), 7. 지방층
  // 골 깊이 = (근육량 몫) × (살이 덮는 몫) + (살이 빠진 몫). 예전에는 근육량 몫에서 살 몫을 뺐는데, 근육량 몫이 한도(2.4)를 훌쩍 넘어
  // 근육량 3 이상이면 체지방을 올려도 골이 그대로 깊었음 (살이 붙은 몸도 껍질을 벗긴 듯 보임). 곱하면 근육량과 상관없이 살이 골을 덮음.
  const N = M.Ns, def = Math.max(0, Math.min(2.4, 1 + GROOVE_PER_MASS * (MUSC - 1)) * Math.max(0, 1 - GROOVE_COVER * Math.max(0, FV - 1)) + LEAN_GROOVE * Math.max(0, 1 - FV));   // 살이 얇을수록 근육 사이 골만 깊게
  M.fgd = Math.max(0, M.groove.d * def);
  if (def > 0) { const G = M.groove.M, gd = M.groove.d * def; for (let i = 0; i < n; i++) { const s = gd * G[i]; V[3*i] -= s * N[3*i]; V[3*i+1] -= s * N[3*i+1]; V[3*i+2] -= s * N[3*i+2]; } }
  //    살찔수록 두꺼운 지방이 아래로 쏠리고(처짐 S), 배 속 내장 지방이 배 벽을 통째로 밀어냄(V). K는 체지방과 상관없는 기본 살 (보통 몸에도 있는 두께)
  if (FE !== 1 || ((M.fat.W || M.fat.Wl) && WAIST_AT1) || M.fat.K || (M.shapes && M.shapes.length)) { const F = M.fat, Fm = F.M, fd = F.d * (FE - 1) * (FE < 1 ? LEAN_SHRINK : 1 + FAT_HIGH * Math.max(0, FE - FAT_HIGH0));
    const w = F.S && FE > 1 ? Math.min(1, F.sag * (FE - 1)) : 0, vd = F.V && FE > 1 ? F.vd * Math.pow(FE - 1, 0.8) * Math.min(1, (FE - 1) / VISC_EASE) : 0, wd = F.W && FE < 1 + WAIST_AT1 ? F.wd * Math.min(WAIST_MAX, 1 + WAIST_AT1 - FE) : 0;
    const wl = F.Wl ? F.wd * Math.min(WAIST_MAX, 1 + WAIST_AT1 - Math.min(FE, 1)) : 0;   // 살이 빠질 때만 가늘어지는 자리 (Wl): 허리(W)와 같은 식이되 체지방 1을 넘어도 풀리지 않음 (살이 쪄도 거의 굵어지지 않는 아래팔 등)
    const u = F.U && FE > FAT_SPREAD0 ? Math.min(FAT_SPREAD_MAX, (FE - FAT_SPREAD0) / 2) : 0;   // 아주 살찌면 지방이 허리 띠에서 온몸으로 번짐, 지방이 빠질수록 허리 둘레가 가늘어짐
    const bd = F.B && FE > 1 ? F.bd * (FE - 1) : 0;   // 살찔수록 가슴살·뱃살이 따로 더 붙음
    // 모양 지도: 근육이 커지고 살이 빠질수록 드러나는 모양(가슴 근육 윤곽, 옆구리) 또는 늘 있는 모양. 무게 = c + m·(근육량-1) + f·(1-체지방), 0~1.
    //    g가 있으면 체지방 1을 넘는 쪽은 f 대신 g를 씀 (살이 빠질 때 드러나는 빠르기와 살이 찔 때 묻히는 빠르기가 다른 윤곽)
    const SH = (M.shapes || []).map(sh => ({M: sh.M, F: sh.F, w: Math.max(0, Math.min(1, sh.c + sh.m * (MUSC - 1) + (FV > 1 ? sh.g : sh.f) * (1 - FV)))})).filter(sh => sh.w > 0);
    M.fsh = SH.filter(sh => sh.F);   // 잘게 나눈 자리의 값(F)까지 실어 온 모양 지도: 새 정점은 그 자리 값으로 (원래 메시 간격보다 좁은 근육 경계가 번지지 않게)
    //    L: 살이 빠질 때 줄어드는 몫 (어깨처럼 근육 위 살이 얇은 곳은 덜 빠짐)
    const X = M.tmp, NN = musNavN(N), SQ = M.sqOn ? M.sq : null; if (F.V && !M.fV) M.fV = new Float32Array(n); for (let i = 0; i < n; i++) { let m = w ? Fm[i] + w * (F.S[i] - Fm[i]) : Fm[i]; if (u) m += u * (F.U[i] - m); if (fd < 0 && F.L) m *= F.L[i]; let s = fd * m + (F.K ? F.kd * F.K[i] : 0) + (bd ? bd * F.B[i] : 0) - (wd ? wd * F.W[i] : 0) - (wl ? wl * F.Wl[i] : 0); const q = SQ ? 1 + Math.min(1, SQUEEZE_BELLY * F.V[i]) * (Math.max(1, Math.min(SQUEEZE_MAX, SQ[3*i])) - 1) : 1; if (s > 0) s *= q; X[3*i] = s; X[3*i+1] = F.V ? F.V[i] * q : 0; X[3*i+2] = 0; }
    if (F.nav) musSmooth(X, NAV_FAT_ITS, musNavB());   // 지방 두께·내장 지방 값을 배꼽 둘레에서 고르게
    //    두꺼운 살은 넓게 편 방향으로 얹음: 굽힌 몸의 오목한 자리(숙인 배, 접힌 옆구리)는 법선이 서로 마주 보아, 법선대로 두껍게 얹으면 윗배가 아랫배 속으로 파고듦.
    //    살이 얇으면 법선 그대로(굴곡을 따름), FAT_DIR_T보다 두꺼우면 둘레와 같은 방향 (배가 접혀도 한 덩어리로 밖으로 나옴)
    const WN = FE > 1 ? (M.wN || (M.wN = new Float32Array(3 * n))) : null; if (WN) { WN.set(N); musSmooth(WN, FAT_DIR_ITS, null); }
    //    눌린 배는 한 방향으로: 숙인 배는 접힌 금 위아래의 법선이 크게 마주 보아, 넓게 편 방향으로도 윗배가 아랫배 위로 챙처럼 겹침.
    //    배(내장 지방 지도 V가 있는 자리)에서 눌린 몫으로 무게를 준 평균 법선 = 접힌 금이 바라보는 쪽. 눌린 자리의 살은 그쪽으로만 나옴 (한 덩어리로 불룩)
    let cdir = null, CA = null;
    if (SQ && F.V) { let x = 0, y = 0, z = 0; for (let i = 0; i < n; i++) { const w = F.V[i] * Math.max(0, SQ[3*i] - 1); if (w > 0) { x += w * N[3*i]; y += w * N[3*i+1]; z += w * N[3*i+2]; } }
      const l = Math.hypot(x, y, z); if (l > 1e-6) { cdir = [x / l, y / l, z / l]; CA = M.sqA || (M.sqA = new Float32Array(n)); for (let i = 0; i < n; i++) CA[i] = Math.min(1, SQUEEZE_BELLY * F.V[i]) * Math.max(0, Math.min(1, (SQ[3*i] - 1) / SQUEEZE_DIR)); } }
    const TF = M.bulk ? M.bulk.taper : null;   // 살도 손목·발목으로 갈수록 얇게 (손·발은 살이 거의 안 붙어, 안 줄이면 손목에 고무줄로 묶은 듯한 턱이 섬)
    for (let i = 0; i < n; i++) { const s = X[3*i] * (TF ? FAT_WRIST + (1 - FAT_WRIST) * TF[i] : 1); if (F.V) M.fV[i] = X[3*i+1]; let dx = NN[3*i], dy = NN[3*i+1], dz = NN[3*i+2];
      if (WN && s > 0) { const a = Math.min(1, s / FAT_DIR_T), l = Math.hypot(WN[3*i], WN[3*i+1], WN[3*i+2]) || 1; dx += a * (WN[3*i] / l - dx); dy += a * (WN[3*i+1] / l - dy); dz += a * (WN[3*i+2] / l - dz); const q = Math.hypot(dx, dy, dz) || 1; dx /= q; dy /= q; dz /= q; }
      if (CA && CA[i] > 0) { const a = CA[i]; dx += a * (cdir[0] - dx); dy += a * (cdir[1] - dy); dz += a * (cdir[2] - dz); const q = Math.hypot(dx, dy, dz) || 1; dx /= q; dy /= q; dz /= q; }
      X[3*i] = s * dx; X[3*i+1] = s * dy; X[3*i+2] = s * dz; }
    //    내장 지방은 배 벽을 통째로 밀어냄: 넓게 편 법선 쪽으로 (배꼽 둘레 오목한 면의 법선을 따라 밀면 배꼽 둘레에 판이 섬)
    if (vd) { const VN = WN || M.vN || (M.vN = new Float32Array(3 * n)); if (!WN) { VN.set(N); musSmooth(VN, VISC_NSMOOTH, null); }
      for (let i = 0; i < n; i++) { const v = M.fV[i]; if (!v) continue; const a = 3*i, l = Math.hypot(VN[a], VN[a+1], VN[a+2]) || 1, c = CA ? CA[i] : 0; let dx = VN[a] / l, dy = VN[a+1] / l, dz = VN[a+2] / l;
        if (c > 0) { dx += c * (cdir[0] - dx); dy += c * (cdir[1] - dy); dz += c * (cdir[2] - dz); const q = Math.hypot(dx, dy, dz) || 1; dx /= q; dy /= q; dz /= q; }
        const s = vd * v; X[a] += s * dx; X[a+1] += s * dy; X[a+2] += s * dz; } }
    musSmooth(X, FAT_SMOOTH, null);
    for (let k = 0; k < 3 * n; k++) V[k] += X[k];
    // 모양 지도는 지방층처럼 넓게 펴지 않고 그대로 (펴면 윤곽이 뭉개져 거의 안 보임)
    for (const sh of SH) for (let i = 0; i < n; i++) { const s = sh.w * sh.M[i]; if (!s) continue; V[3*i] += s * N[3*i]; V[3*i+1] += s * N[3*i+1]; V[3*i+2] += s * N[3*i+2]; }
    //    살이 붙으면 근육 사이 골짜기부터 메워짐: 넓게 편 면보다 안쪽에 있는 자리는 그 면까지 올리고, 솟은 자리는 조금만 낮춤.
    //    지방층을 법선 쪽으로 고르게 얹기만 하면 근육이 큰 몸은 체지방을 올려도 근육 사이가 그대로 깊어, 살이 붙은 몸도 껍질을 벗긴 듯 보임
    M.fcov = 0;
    if (FV > 1) { const c = M.fcov = Math.min(1, (FV - 1) / (COVER_FULL * (1 + COVER_MASS * Math.max(0, MUSC - 1)))), Cm = musCoverM(), Sm = M.tmp; Sm.set(V); musSmooth(Sm, COVER_FINE, Cm); const Wf = musFoldW(null, V);   // 접힌 관절 둘레는 견주는 면이 모서리를 깎아 낮추지 않게 덜 메움
      for (let i = 0; i < n; i++) { const g = c * 2 * Cm[i] * (Wf ? Wf[i] : 1); if (!g) continue; for (let k = 3*i; k < 3*i + 3; k++) V[k] += g * (Sm[k] - V[k]); }   // 잔 굴곡(힘줄 선·갈비 사이 같은 가는 턱)은 골·턱 가리지 않고 먼저 묻힘
      musSmooth(Sm, COVER_ITS - COVER_FINE, Cm);
      for (let i = 0; i < n; i++) { if (!Cm[i]) continue; const a = 3*i, h = (Sm[a] - V[a]) * N[a] + (Sm[a+1] - V[a+1]) * N[a+1] + (Sm[a+2] - V[a+2]) * N[a+2]; 
        const s = c * 2 * Cm[i] * (Wf ? Wf[i] : 1) * (h > 0 ? h : COVER_PEAK * h); V[a] += s * N[a]; V[a+1] += s * N[a+1]; V[a+2] += s * N[a+2]; } }
    //    팔꿈치·무릎처럼 마디가 접히는 곳은 살이 차오르며 턱이 메워짐: 늘였다 줄였다 번갈아 펴서 (Taubin) 굵기는 그대로, 위팔·아래팔 사이 턱만 매끈하게
    if (F.J && FE > 1) { const g = Math.min(1, (FE - 1) / 2), J = F.J, A = M.fjA || (M.fjA = new Float32Array(n)), B = M.fjB || (M.fjB = new Float32Array(n));
      for (let i = 0; i < n; i++) { A[i] = 0.5 * g * J[i]; B[i] = -0.53 * g * J[i]; }
      for (let it = 0; it < FAT_FILL_ITS; it++) { musSmooth(V, 1, A); musSmooth(V, 1, B); } } }
  // 8. 젖꼭지처럼 작은 생김새는 근육·지방이 옮긴 몫을 둘레와 고르게 받아 통째로 실려 감 (패이거나 둘레에 판이 서지 않게)
  if (M.ride) { const R = M.ride.M, X = M.Rd || (M.Rd = new Float32Array(3 * n));
    for (let k = 0; k < 3 * n; k++) X[k] = V[k] - V0[k];
    musSmooth(X, M.ride.its, R);
    for (let i = 0; i < n; i++) { if (!R[i]) continue; for (let c = 0; c < 3; c++) { const k = 3*i+c; V[k] = V0[k] + X[k]; } }
    // 생김새 자체를 둥글게 다듬음: 몸 메시의 찡그린 결을 펴고 작은 둥근 봉우리를 얹음
    const coreFill = () => { const E = M.E;
      if (!M.rideCE) { const c = new Uint8Array(n); for (let i = 0; i < n; i++) if (R[i] >= 0.999) c[i] = 1;
        const L = []; for (let e = 0; e < E.length; e += 2) if (c[E[e]] || c[E[e+1]]) L.push(E[e], E[e+1]);
        M.rideCE = Uint32Array.from(L); M.rideCV = Uint32Array.from([...Array(n).keys()].filter(i => c[i])); M.rideCm = c;
        M.rideCA = new Float32Array(3 * n); M.rideCD = new Float32Array(n); }
      const CE = M.rideCE, CV = M.rideCV, c = M.rideCm, A = M.rideCA, D = M.rideCD;
      for (let it = 0; it < RIDE_CORE_ITS; it++) {
        for (const i of CV) { A[3*i] = A[3*i+1] = A[3*i+2] = 0; D[i] = 0; }
        for (let e = 0; e < CE.length; e += 2) { const a = CE[e], b = CE[e+1];
          if (c[a]) { A[3*a] += V[3*b]; A[3*a+1] += V[3*b+1]; A[3*a+2] += V[3*b+2]; D[a]++; }
          if (c[b]) { A[3*b] += V[3*a]; A[3*b+1] += V[3*a+1]; A[3*b+2] += V[3*a+2]; D[b]++; } }
        for (const i of CV) for (let k = 0; k < 3; k++) V[3*i+k] = 0.5 * V[3*i+k] + 0.5 * A[3*i+k] / D[i]; } };
    if (RIDE_CORE_ITS) coreFill();
    if (M.ride.S && M.ride.sits) {   // 마스크 안 가장자리만 골라 여러 번 (몸 전체를 돌지 않게)
      // 얇은 판처럼 펴기(굽음의 변화만 없앰): 둘레 가슴의 둥근 굽음을 그대로 이어받아, 막처럼 펴서 평평한 원판이 서지 않게
      const Sm = M.ride.S, E = M.E, deg = M.deg;
      if (!M.rideE) { const r1 = new Uint8Array(n); for (let e = 0; e < E.length; e += 2) if (Sm[E[e]] || Sm[E[e+1]]) r1[E[e]] = r1[E[e+1]] = 1;
        const L = []; for (let e = 0; e < E.length; e += 2) if (r1[E[e]] || r1[E[e+1]]) L.push(E[e], E[e+1]);
        M.rideE = Uint32Array.from(L); M.rideR = Uint32Array.from([...new Set(L)].filter(i => r1[i])); M.rideV = M.rideR.filter(i => Sm[i]);
        M.rideA = new Float32Array(3 * n); M.rideL = new Float32Array(3 * n); }
      const LE = M.rideE, LR = M.rideR, LV = M.rideV, A = M.rideA, Lp = M.rideL;
      const lap = (X, Y) => { for (const i of LR) A[3*i] = A[3*i+1] = A[3*i+2] = 0;
        for (let e = 0; e < LE.length; e += 2) { const a = 3 * LE[e], b = 3 * LE[e+1]; A[a] += X[b]; A[a+1] += X[b+1]; A[a+2] += X[b+2]; A[b] += X[a]; A[b+1] += X[a+1]; A[b+2] += X[a+2]; }
        for (const i of LR) { const d = deg[i] || 1; for (let c = 0; c < 3; c++) { const k = 3*i+c; Y[k] = A[k] / d - X[k]; } } };
      for (let it = 0; it < M.ride.sits * RIDE_PLATE_X; it++) {
        lap(V, Lp);
        lap(Lp, M.rideB || (M.rideB = new Float32Array(3 * n)));
        const B = M.rideB; for (const i of LV) { const g = RIDE_PLATE_MU * Sm[i]; for (let c = 0; c < 3; c++) { const k = 3*i+c; V[k] -= g * B[k]; } } } }
    if (M.ride.bump) { const Bp = M.ride.bump, N = M.VN; musNormals(V, N);
      // 꼭지는 양쪽 젖꼭지마다 한 방향(둘레 평균 법선)으로 솟게: 점마다 법선대로 밀면 잔 구김을 따라 각진 뿔이 됨
      const nm = [0, 0, 0, 0, 0, 0]; for (let i = 0; i < n; i++) { const b = Bp[i]; if (!b) continue; const o = V[3*i] > 0 ? 0 : 3; for (let c = 0; c < 3; c++) nm[o+c] += b * N[3*i+c]; }
      for (const o of [0, 3]) { const l = Math.hypot(nm[o], nm[o+1], nm[o+2]) || 1; for (let c = 0; c < 3; c++) nm[o+c] /= l; }
      for (let i = 0; i < n; i++) { const b = Bp[i]; if (!b) continue; const o = V[3*i] > 0 ? 0 : 3; V[3*i] += b * nm[o]; V[3*i+1] += b * nm[o+1]; V[3*i+2] += b * nm[o+2]; } } }
  if (M.pose.length) musPose(V);
  return V;
}
// 무늬 그림: 근육 경계선과 결을 살빛에 곱해 입힘 (굴곡만으로는 메시 간격보다 가는 선이 안 나옴).
// 그림 두 장(앞·뒤)은 몸을 기준 자세로 세워 앞에서 본 자리에 맞춘 것이고, 정점마다 그 자리(A: 0~1)와 앞(+)·뒤(-)를 바라보는 몫(W)을 받음.
// 옆을 바라보는 면처럼 몫이 0인 자리는 그림의 평균 밝기(a)만 곱함 (무늬가 든 자리만 어두워져 몸 둘레가 밝은 띠로 뜨지 않게).
// 셋째 그림(S)이 있으면 앞·뒤 그림이 닿지 않는 면에 입힘: 정점마다 그 그림에서의 자리(A2: 0~1)와 몫(W2: 0~1)을 따로 받아, 앞·뒤 그림으로 낸 값 위에 몫만큼 섞음.
// 무게는 모양 지도와 같은 식으로 근육량·체지방을 따름 (살이 두꺼우면 사라짐).
function musTexInit(geo, mat, redraw) {
  const T = MUS && MUS.tex; if (!T) return; const n = MESH.count, nt = MESH.total, na = MESH.all || nt, P = MUS.fine ? MUS.fine.P : null, RP = MUS.round ? MUS.round.P : null;
  // 원래 정점의 값을 잘게 나눈 새 정점까지 모서리 가운데 값으로 늘림 (c: 정점마다 값의 개수)
  const grow = (src, c) => { const o = new Float32Array(c * na); o.set(src.subarray(0, c * n));
    for (let j = 0; P && j < nt - n; j++) { const a = P[2*j], b = P[2*j+1], k = n + j; for (let i = 0; i < c; i++) o[c*k+i] = 0.5 * (o[c*a+i] + o[c*b+i]); }
    for (let j = 0; RP && j < na - nt; j++) for (let i = 0; i < c; i++) o[c*(nt+j)+i] = 0.5 * (o[c*RP[2*j]+i] + o[c*RP[2*j+1]+i]);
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
// 잘게 나눈 자리: 새 정점은 모서리 양 끝 법선으로 휜 곡선의 가운데에 두고 (평평한 가운데면 원래 삼각형 면이 각져 보임),
// 그 자리에서 따로 센 칸 높이·골 깊이와 양 끝 값의 평균 차이만큼 법선으로 옮김 (원래 메시 간격보다 좁은 골·칸 경계가 번지지 않음).
// X: 원래 정점 뒤에 새 정점 자리를 이어 붙인 배열 (원래 정점은 이미 다 셈함).
// 맨 마지막 고르기: 잘게 나눈 정점까지 다 얹은 뒤에 남는 잔결(메시 줄을 따라 선 구슬 자국·물결)만 폄. 폈다가 되밀어 큰 모양은 줄지 않음.
// 자료의 bulk.polish: its 횟수, h 펴는 몫, k 되미는 몫 (작을수록 골도 메움), M 정점마다의 몫 (잘게 나눈 정점까지, 0~255), f [체지방 시작, 끝]이 있으면 그 사이에서 차츰 켜짐, pro면 견갑골을 앞으로 내민 만큼만
function polishStep(Y, D, s, q, g, w, m, h) {   // 한 번 고르기 (따로 떼어 두면 브라우저가 빠르게 돌림)
  for (let j = 0, k = 0; j < m; j++) { const e = s[j+1], t = 3 * j, a = h * w[j]; let x = 0, y = 0, z = 0;
    for (; k < e; k++) { const o = q[k], c = g[k]; x += c * Y[o]; y += c * Y[o+1]; z += c * Y[o+2]; }
    D[t] = a * (x - Y[t]); D[t+1] = a * (y - Y[t+1]); D[t+2] = a * (z - Y[t+2]); }
  for (let j = 0, e = 3 * m; j < e; j++) Y[j] += D[j];
}
const POLISH_RING = [0, 0, 0.15, 0.4, 0.7];   // 잘게 나누지 않은 자리에서 몇 칸 떨어졌나에 따른 몫 (그 뒤는 1)
function musRing() {   // 잘게 나누지 않은 자리의 정점은 잔결이 없고, 옆의 촘촘한 줄과 함께 고르면 혼자 꺼져 턱이 섬 → 그대로 두고, 둘레는 차츰 켬
  if (MUS.ring) return MUS.ring; const {S, J} = MUS.nbr, nt = MESH.total, nb = MESH.count, R = MUS.ring = new Float32Array(nt).fill(1); let at = [];
  for (let i = 0; i < nb; i++) for (let k = S[i]; k < S[i+1]; k++) if (J[k] < nb) { at.push(i); R[i] = POLISH_RING[0]; break; }
  const seen = new Uint8Array(nt); for (const i of at) seen[i] = 1;
  for (let d = 1; d < POLISH_RING.length; d++) { const nx = []; for (const i of at) for (let k = S[i]; k < S[i+1]; k++) { const o = J[k]; if (seen[o]) continue; seen[o] = 1; R[o] = POLISH_RING[d]; nx.push(o); } at = nx; }
  return R;
}
// 둥글게: 근육 자료의 round {joints: [관절…]}에 든 부위의 삼각형을 화면에서만 넷으로 나누고, 새 점을 모서리 양 끝 법선으로 휜 곡선 가운데에 둠
// (자료를 늘리지 않고 머리처럼 성긴 부위의 각진 윤곽을 없앰). 새 점은 MESH.total 뒤 (MESH.all까지)에 붙고, 몸 셈에는 들지 않음.
function musRound(T) {   // T: 그릴 삼각형. 돌려줌: 새로 그릴 삼각형 (없으면 T 그대로)
  const O = MUS && MUS.round, nt = MESH.total; MESH.all = nt; if (!O) return T;
  const J = new Set((O.joints || []).map(j => IDX[j]).filter(j => j !== undefined)), PJ = MESH.PJ, inn = t => J.has(PJ[T[t]]) && J.has(PJ[T[t+1]]) && J.has(PJ[T[t+2]]);
  const mid = new Map(), P = [], S0 = [], cnt = [], out = [], H = [], key = (a, b) => a < b ? a * 2097152 + b : b * 2097152 + a;
  const m = (a, b) => { const k = key(a, b); let j = mid.get(k); if (j === undefined) { j = P.length / 2; mid.set(k, j); P.push(a, b); cnt.push(0); } cnt[j]++; return nt + j; };
  for (let t = 0; t < T.length; t += 3) { const a = T[t], b = T[t+1], c = T[t+2]; if (!inn(t)) { out.push(a, b, c); continue; }
    const ab = m(a, b), bc = m(b, c), ca = m(c, a); out.push(a, ab, ca, ab, b, bc, ca, bc, c, ab, bc, ca); H.push(a, b, c); }
  if (!P.length) return T; const n = P.length / 2;
  O.P = Uint32Array.from(P); O.H = Uint32Array.from(H); O.E = Uint8Array.from(cnt, c => c < 2 ? 1 : 0);   // E: 나누지 않은 쪽과 맞닿은 모서리 (틈이 안 생기게 곧은 가운데)
  O.nr = new Float32Array(3 * nt); O.V = Uint32Array.from(new Set(H)); MESH.all = nt + n;
  const Q = new Uint8Array(MESH.all); Q.set(PJ.subarray(0, nt)); for (let j = 0; j < n; j++) Q[nt+j] = PJ[P[2*j]]; MESH.PJ = Q;
  return Uint32Array.from(out);
}
function musRoundUp(X) {
  const O = MUS && MUS.round; if (!O || !O.P) return; const N = O.nr, H = O.H, P = O.P, nt = MESH.total; for (const i of O.V) N[3*i] = N[3*i+1] = N[3*i+2] = 0;
  for (let t = 0; t < H.length; t += 3) { const a = 3 * H[t], b = 3 * H[t+1], c = 3 * H[t+2], ux = X[b] - X[a], uy = X[b+1] - X[a+1], uz = X[b+2] - X[a+2], vx = X[c] - X[a], vy = X[c+1] - X[a+1], vz = X[c+2] - X[a+2];
    const x = uy * vz - uz * vy, y = uz * vx - ux * vz, z = ux * vy - uy * vx; for (const k of [a, b, c]) { N[k] += x; N[k+1] += y; N[k+2] += z; } }
  for (const i of O.V) { const l = Math.hypot(N[3*i], N[3*i+1], N[3*i+2]) || 1; N[3*i] /= l; N[3*i+1] /= l; N[3*i+2] /= l; }
  for (let j = 0; j < P.length / 2; j++) { const a = 3 * P[2*j], b = 3 * P[2*j+1], k = 3 * (nt + j), ex = X[b] - X[a], ey = X[b+1] - X[a+1], ez = X[b+2] - X[a+2];
    const cw = O.E[j] ? 0 : Math.max(0, N[a] * N[b] + N[a+1] * N[b+1] + N[a+2] * N[b+2]) / 8, ea = (ex * N[a] + ey * N[a+1] + ez * N[a+2]) * cw, eb = (ex * N[b] + ey * N[b+1] + ez * N[b+2]) * cw;
    for (let c = 0; c < 3; c++) X[k+c] = 0.5 * (X[a+c] + X[b+c]) + eb * N[b+c] - ea * N[a+c]; }
}
function musRoundNr(N) {   // 나눈 쪽과 나누지 않은 쪽이 맞닿은 모서리: 새 점의 법선은 한쪽 면만 보고 나오므로 양 끝 법선의 가운데로 (이음매에 점선이 안 보이게)
  const O = MUS && MUS.round; if (!O || !O.P) return; const P = O.P, nt = MESH.total;
  for (let j = 0; j < O.E.length; j++) { if (!O.E[j]) continue; const a = 3 * P[2*j], b = 3 * P[2*j+1], k = 3 * (nt + j), x = N[a] + N[b], y = N[a+1] + N[b+1], z = N[a+2] + N[b+2], l = Math.hypot(x, y, z) || 1; N[k] = x / l; N[k+1] = y / l; N[k+2] = z / l; }
}
function musPolish(X) {
  const L = MUS && MUS.fine && MUS.bulk ? MUS.bulk.polish : null; if (!L || !L.length) return; const nt = MESH.total;
  if (!MUS.nbr) { const T = MUS.fine.T, S = new Uint32Array(nt + 1), key = new Set(), e = [];   // 이웃 목록 (한 번만)
    for (let t = 0; t < T.length; t += 3) for (let k = 0; k < 3; k++) { const a = T[t+k], b = T[t+(k+1)%3], q = a < b ? a * nt + b : b * nt + a; if (key.has(q)) continue; key.add(q); e.push(a, b); S[a+1]++; S[b+1]++; }
    for (let i = 0; i < nt; i++) S[i+1] += S[i]; const J = new Uint32Array(S[nt]), at = S.slice(); for (let i = 0; i < e.length; i += 2) { J[at[e[i]]++] = e[i+1]; J[at[e[i+1]]++] = e[i]; } 
    // 이웃 몫은 쉬는 자세의 변 길이에 거꾸로: 촘촘한 데와 성긴 데가 맞닿은 줄에서 그냥 평균 내면 정점이 한쪽으로 쏠려 턱이 섬
    const V = new Float32Array(3 * nt), P = MUS.fine.P, nb = MESH.count, G = new Float32Array(J.length); V.set(MESH.V.subarray(0, 3 * nb)); for (let j = 0; j < nt - nb; j++) for (let c = 0; c < 3; c++) V[3*(nb+j)+c] = 0.5 * (V[3*P[2*j]+c] + V[3*P[2*j+1]+c]);
    for (let i = 0; i < nt; i++) { let t = 0; for (let k = S[i]; k < S[i+1]; k++) { const o = 3 * J[k]; G[k] = 1 / Math.max(1e-4, Math.hypot(V[3*i] - V[o], V[3*i+1] - V[o+1], V[3*i+2] - V[o+2])); t += G[k]; } for (let k = S[i]; k < S[i+1]; k++) G[k] /= t; }
    MUS.nbr = {S, J, G}; }
  const {S, J, G} = MUS.nbr;
  for (const p of L) { if (p.M.length !== nt) continue; const g = p.f ? Math.max(0, Math.min(1, (FAT - p.f[0]) / (p.f[1] - p.f[0]))) : 1, its = Math.round(p.its * g * (p.pro ? Math.max(...musProtract()) : 1)); if (!its) continue;
    if (!p.I) {   // 고를 정점을 앞에, 그 이웃을 뒤에 모아 번호를 다시 매김 (흩어진 자리를 오가지 않아 빠름)
      const I = []; const R = musRing(); for (let i = 0; i < nt; i++) if (p.M[i] * R[i] > 0.005) I.push(i); const m = I.length, id = new Int32Array(nt).fill(-1); I.forEach((i, j) => { id[i] = j; });
      const s = new Uint32Array(m + 1), q = [], gw = []; for (let j = 0; j < m; j++) { for (let k = S[I[j]]; k < S[I[j]+1]; k++) { const o = J[k]; if (id[o] < 0) { id[o] = I.length; I.push(o); } q.push(3 * id[o]); gw.push(G[k]); } s[j+1] = q.length; }
      p.n = m; p.I = Uint32Array.from(I); p.s = s; p.q = Uint32Array.from(q); p.g = Float32Array.from(gw); p.w = Float32Array.from({length: m}, (_, j) => R[I[j]] * Math.min(1, p.M[I[j]])); p.X = new Float32Array(3 * I.length); p.D = new Float32Array(3 * m); }
    const {I, s, q, g: gw, w, X: Y, D, n: m} = p; for (let j = 0; j < I.length; j++) { const i = 3 * I[j]; Y[3*j] = X[i]; Y[3*j+1] = X[i+1]; Y[3*j+2] = X[i+2]; }
    for (let it = 0; it < 2 * its; it++) { const h = it % 2 ? -p.k : p.h; if (h) polishStep(Y, D, s, q, gw, w, m, h); }
    for (let j = 0; j < m; j++) { const i = 3 * I[j]; X[i] = Y[3*j]; X[i+1] = Y[3*j+1]; X[i+2] = Y[3*j+2]; } }
}
function musFine(X) {
  const F = MUS && MUS.fine; if (!F) return;
  const n = MESH.count, P = F.P, Dm = MUS.domes ? MUS.domes.M : null, Lm = MUS.lift ? MUS.lift.M : null, G = MUS.groove.M, s0 = MUS.fs0 || 0, gd = MUS.fgd || 0, l0 = MUS.fl0 || 0;
  if (!F.h || F.h.length !== n + F.n) { F.h = new Float32Array(n + F.n); F.nr = new Float32Array(3 * (n + F.n)); }
  const h = F.h, nr = F.nr; musNormals(X.subarray(0, 3 * n), nr.subarray(0, 3 * n));
  const SH = MUS.fsh || [], cv = 1 - (MUS.fcov || 0);
  for (let i = 0; i < n; i++) h[i] = s0 * (Dm ? Dm[i] : 0) + l0 * (Lm ? Lm[i] : 0) - gd * G[i];
  for (const sh of SH) { const w = sh.w, A = sh.M; for (let i = 0; i < n; i++) h[i] += w * A[i]; }
  for (let j = 0; j < F.n; j++) {
    const a = P[2*j], b = P[2*j+1], k = n + j; h[k] = s0 * F.D[j] + l0 * (F.L ? F.L[j] : 0) - gd * F.G[j];
    for (const sh of SH) h[k] += sh.w * sh.F[j];
    const ax = nr[3*a], ay = nr[3*a+1], az = nr[3*a+2], bx = nr[3*b], by = nr[3*b+1], bz = nr[3*b+2];
    const ex = X[3*b] - X[3*a], ey = X[3*b+1] - X[3*a+1], ez = X[3*b+2] - X[3*a+2], cw = Math.max(0, ax * bx + ay * by + az * bz) / 8, ea = (ex * ax + ey * ay + ez * az) * cw, eb = (ex * bx + ey * by + ez * bz) * cw;   // 법선이 크게 갈리는 골·주름에서는 곧은 가운데 (휜 곡선이 튀어나오지 않게)
    let nx = ax + bx, ny = ay + by, nz = az + bz; const l = Math.hypot(nx, ny, nz) || 1; nx /= l; ny /= l; nz /= l;
    nr[3*k] = nx; nr[3*k+1] = ny; nr[3*k+2] = nz;
    const d = cv * (h[k] - 0.5 * (h[a] + h[b]));   // 살이 덮은 만큼 잔 굴곡도 얕게
    X[3*k] = 0.5 * (X[3*a] + X[3*b]) + eb * bx - ea * ax + d * nx; X[3*k+1] = 0.5 * (X[3*a+1] + X[3*b+1]) + eb * by - ea * ay + d * ny; X[3*k+2] = 0.5 * (X[3*a+2] + X[3*b+2]) + eb * bz - ea * az + d * nz;
  }
}
