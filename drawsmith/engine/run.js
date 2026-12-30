// 몸 셈 엔진을 화면 없이 돌림 (drawsmith figure가 부름): node run.js <일감.json> <나올 파일>
// 일감: {pack: 몸 꾸러미 폴더, pose, muscle, fat, face(번호나 이름), hair, unwring(false면 꼬인 팔을 그대로 둠)}
// 나올 파일: 첫 줄 JSON 머리말({parts: [{name, verts, tris}]}), 이어서 덩어리마다 정점(f32 ×3), 색(f32 ×3), 관절 번호(u8), 삼각형(u32 ×3)
// 엔진 파일들은 편집기 쪽에서도 한 모듈로 이어 붙여 씀 (tools/poseeditor/build.py). 여기서도 같은 차례로 이어 붙임.
'use strict';
const fs = require('fs'), path = require('path');
const job = JSON.parse(fs.readFileSync(process.argv[2], 'utf8')), rd = f => JSON.parse(fs.readFileSync(path.join(job.pack, f), 'utf8'));
const src = f => fs.readFileSync(path.join(__dirname, f), 'utf8');
const D = rd('pack.json'), F = D.files;
const main = `
const N = D.names, PAR = D.parents, OFF = D.offsets, FR = D.frames, CH = D.chains, IDX = {}; N.forEach((n, i) => IDX[n] = i);
${src('solver.js')}
const clone = o => JSON.parse(JSON.stringify(o));
let pose = clone(job.pose), S = solve(pose); const SIDES = ['left', 'right'], locks = new Set();
${['checks.js', 'skin.js', 'form.js', 'feet.js', 'muscle.js', 'contact.js', 'flesh.js', 'shape.js', 'head.js', 'arms.js'].map(src).join('\n')}
const m = rd(F.mesh); if (F.feet) m.feet = rd(F.feet); meshLoad(m); MUS = musLoad(m.muscle); if (F.flesh) fleshLoad(rd(F.flesh));
const st = D.start || (MUS && MUS.start) || [1, 1]; MUSC = job.muscle ?? st[0]; FAT = job.fat ?? st[1];
meshFine(); if (MESH.feet) S = solve(pose);
const unwrung = []; if (job.unwring !== false) for (const s of SIDES) { const w = armWring(s); if (Math.abs(w) > WRING.bad && unwring(s)) unwrung.push({side: s, from: Math.round(Math.abs(w)), to: Math.round(Math.abs(armWring(s)))}); }   // 어깨에서 짜인 팔만 풂
const X = new Float32Array(3 * MESH.all); let T = feetTris(MUS && MUS.fine ? MUS.fine.T : MESH.I); const parts = [];
if (F.head) { headData(rd(F.head)); if (F.expr) exprData(rd(F.expr)); if (F.hair && job.hair !== false) hairData(rd(F.hair));
  if (job.face !== undefined && job.face !== null) { FACE = typeof job.face === 'number' ? job.face : HEAD.FC.findIndex(f => f.name === job.face); if (!HEAD.FC[FACE]) throw new Error('얼굴형이 없습니다: ' + job.face + ' (있는 것: ' + HEAD.FC.map(f => f.name).join(', ') + ')'); }
  T = headTris(T); }
bodyShape(X); const skinC = [0.74, 0.72, 0.70], fill = (n, f) => { const c = new Float32Array(3 * n); for (let i = 0; i < n; i++) { const q = f(i); c[3*i] = q[0]; c[3*i+1] = q[1]; c[3*i+2] = q[2]; } return c; };
parts.push({name: 'body', V: X, C: fill(MESH.all, () => skinC), J: MESH.PJ.slice(0, MESH.all), T: Uint32Array.from(T)});
if (HEAD) { const H = HEAD; headUpdate(X);
  parts.push({name: 'head', V: H.Y, C: fill(H.n, i => { if (!H.S[i]) return [H.C[3*i], H.C[3*i+1], H.C[3*i+2]]; const h = H.K ? H.K[i] : 0, a = H.A ? H.A[i] : 1; return skinC.map((v, k) => a * (v + h * ((H.kc ? H.kc[k] : v) - v))); }),
    J: Uint8Array.from({length: H.n}, (_, i) => MESH.PJ[H.I[3*i]]), T: Uint32Array.from(H.T)});
  if (HAIR) { const n = HAIR.X.length / 3, Y = new Float32Array(3 * n); for (let i = 0; i < n; i++) { const q = add(mv(HAIR.A, [HAIR.X[3*i], HAIR.X[3*i+1], HAIR.X[3*i+2]]), HAIR.t); Y[3*i] = q[0]; Y[3*i+1] = q[1]; Y[3*i+2] = q[2]; }
    parts.push({name: 'hair', V: Y, C: HAIR.C, groups: HAIR.groups, J: new Uint8Array(n).fill(IDX['head']), T: HAIR.T}); } }
let turns = null; if (job.turns) { const TS = boneT().TS; turns = []; for (let i = 0; i < MESH.count; i++) turns.push(scRot(i, TS).flat()); }   // 정점마다 뼈가 돌린 만큼 (겉모양 한 겹을 쉬는 자세로 되돌려 적을 때: drawsmith iron)
return {parts, joints: S.P, scap: S.scap, turns, checks: checks().out, unwrung, muscle: MUSC, fat: FAT, face: HEAD && HEAD.FC[FACE] ? HEAD.FC[FACE].name : null};
`;
const out = new Function('D', 'F', 'job', 'rd', main)(D, F, job, rd);
const bytes = a => Buffer.from(a.buffer, a.byteOffset, a.byteLength);
const head = {muscle: out.muscle, fat: out.fat, face: out.face, joints: out.joints, scap: out.scap, checks: out.checks, unwrung: out.unwrung, ...(out.turns ? {turns: out.turns} : {}), parts: out.parts.map(p => ({name: p.name, verts: p.V.length / 3, tris: p.T.length / 3, ...(p.groups ? {groups: p.groups} : {})}))};
fs.writeFileSync(process.argv[3], Buffer.concat([Buffer.from(JSON.stringify(head) + '\n', 'utf8'), ...out.parts.flatMap(p => [bytes(p.V), bytes(p.C), bytes(p.J), bytes(p.T)])]));
