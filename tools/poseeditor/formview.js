// ---------- 다른 몸 (D.forms: build_form.py가 넣음. 셈은 엔진 form.js) ----------
// D.forms: [{key, name, file}], D.presets[].pose는 몸마다 {key: 자세} 묶음일 수 있음. 저장한 자세에는 그 몸의 이름(body)이 남음
let formKey = null, formSize = 1;   // formSize: 이 몸의 다리 길이 (자세를 다른 몸으로 옮길 때의 비율)
const formGot = {}, suitU = {suitC: {value: 0}, suitT: {value: 0}, suitP: {value: 0}};
const formLeg = P => norm(sub(P['hip.left'], P['knee.left'])) + norm(sub(P['knee.left'], P['ankle.left']));
async function formLoad(key) {   // 몸 자료를 받아 뼈대에 맞춤 (한 번 받은 몸은 다시 안 받음)
  const it = D.forms.find(f => f.key === key);
  if (!formGot[key]) { const r = await fetch(it.file); if (!r.ok) throw new Error('몸 자료 ' + r.status); const j = await r.json(), f = s => b64(s, Float32Array); formGot[key] = {...formData(j), suit: {...j.suit, at: f(j.suit.at), on: f(j.suit.on), nail: j.suit.nail ? f(j.suit.nail) : null, fold: j.suit.fold ? f(j.suit.fold) : null}}; }
  const F = FORMS = formGot[key]; formKey = key; $('musbox').hidden = false;
  for (const [id, L] of [['mus_m', F.muscle], ['mus_f', F.fat]]) { const e = $(id); e.min = L[0]; e.max = L[L.length - 1]; if (e.dataset.set !== '1') { e.value = 0; e.dataset.set = '1'; } $(id + '_o').value = (+e.value).toFixed(2); }
  formBuild(); formSize = formLeg(FORM.P); suitShow();
}
function formBuild() { formSet(formMix(FORMS, +$('mus_m').value, +$('mus_f').value)); FRAD = null; FISTC = {}; }
function formScale(p, k) {   // 자세의 자리들을 바닥 기준으로 늘리거나 줄임
  const q = clone(p); for (const c of q.curves) c.points = c.points.map(v => mul(v, k)); for (const n in q.ik) { q.ik[n].target = mul(q.ik[n].target, k); q.ik[n].pole = mul(q.ik[n].pole, k); } return q; }
function formPose(d) {   // 불러올 자세를 지금 몸에 맞춤
  if (!d.pose.format) return clone(d.pose[formKey]); const b = d.pose.body, F = b && formGot[b];
  return F && b !== formKey ? formScale(d.pose, formSize / formLeg(formMix(F, 0, 0).P)) : d.pose; }
async function formPick(key) {
  if (key === formKey) return; const was = JSON.stringify(pose), old = formSize, k0 = formKey, d = D.presets.find(q => !q.pose.format && JSON.stringify(q.pose[k0]) === was);
  setMsg('몸 불러오는 중…'); try { await formLoad(key); } catch (e) { setMsg('몸을 못 불러왔습니다 (' + e.message + ')'); return; }
  pose = d ? clone(d.pose[key]) : formScale(pose, formSize / old); for (const b of $('form_pick').children) b.classList.toggle('on', b.dataset.k === key);
  undo = []; redo = []; reset(); setMsg(D.forms.find(f => f.key === key).name);
}
let formWait = 0;
function formUI() {
  const box = $('form_pick'); box.hidden = false; box.style.marginTop = '0'; $('t_sculpt').hidden = true; { const top = document.createElement('div'), h = document.createElement('h2'); h.textContent = '몸'; top.append(h, box, $('musbox')); document.querySelector('aside').prepend(top); }
  Object.assign($('stage').style, {position: 'sticky', top: '12px', alignSelf: 'start'});   // 막대를 내리며 만져도 몸이 보이게
  $('mus_hint').textContent = '0이 그대로의 몸입니다. 근육량을 올리면 근육이 드러나고, 체지방은 0보다 낮추면 마른 몸, 올리면 살이 붙은 몸이 됩니다. 자세는 그대로 둡니다.';
  for (const f of D.forms) { const b = document.createElement('button'); b.textContent = f.name; b.dataset.k = f.key; b.classList.toggle('on', f === D.forms[0]); b.onclick = () => formPick(f.key); box.appendChild(b); }
  for (const id of ['mus_m', 'mus_f']) $(id).addEventListener('input', () => { $(id + '_o').value = (+$(id).value).toFixed(2); if (!FORMS || formWait) return;
    formWait = requestAnimationFrame(() => { formWait = 0; formBuild(); S = solve(pose); update(); syncProxy(); }); });
}
if (D.forms) formUI();
// 수영복: 선 자세에서 읽은 자리(at = 옆, 높이, 앞뒤, 앞을 보는 몫)를 정점에서 받아, 천과 끈의 경계는 화소마다 셈함 (메시 간격보다 가는 끈도 또렷하게)
const SUIT = `
varying vec4 vAt; varying float vOn; uniform float suitC, suitT, suitP;
float seg(vec2 p, vec2 a, vec2 b) { vec2 d = b - a; return distance(p, a + clamp(dot(p - a, d) / dot(d, d), 0., 1.) * d); }
vec2 suit() {
  float ax = abs(vAt.x), y = vAt.y, z = vAt.z, C = suitC, T = suitT; bool f = z > 0.; vec2 q = vec2(ax, y);
  float r = atan(ax, z + 4.) * 15., t = clamp((y - 111.6) / 17.2, 0., 1.), u = 1. - clamp(t / .22, 0., 1.);
  float o = 9.4 + 7.6 * (1. - pow(t, 1.9)) - u * u, n = .55 + 8.3 * pow(t, 1.2);
  float cup = f ? min(min((o - r) * .85, (r - n) * .9), min(y - 111.6, 128.3 - y)) : -9.;
  float band = !f || ax < 13. ? .45 - abs(y - 111.4) : -9.;
  float neck = vAt.w > 0. ? .33 - seg(q, vec2(suitP, 127.9), vec2(6.2, T + 1.)) : .33 - min(seg(q, vec2(6.2, T + 1.), vec2(6., T - 1.)), seg(q, vec2(6., T - 1.), vec2(0., T - 3.2)));
  if (y < 126. || y > T + 1.5) neck = -9.;
  float low = mix(C - 1.2 + (87.2 - C) * pow(clamp(ax / 14.5, 0., 1.), 1.25), C - .6 + ax / 15.5 * (86. - C), smoothstep(-7., 1., z));   // 가랑이 밑에서 앞뒤 선이 이어지게
  float a = clamp(ax / 16., 0., 1.), b = clamp(ax / 14., 0., 1.), high = f ? 85.6 + 1.7 * a * a : 88. - 1.2 * b * b;
  float brief = ax < 14.6 ? min(y - low, high - y) : -9., side = ax >= 13.6 ? .4 - abs(y - 86.6) : -9.;
  return vOn > .6 ? vec2(max(cup, brief), max(max(band, neck), side)) : vec2(-9.);
}`;
// 발가락 마디의 살 주름: 격자(1mm)보다 가늘어 높이로 셈해 면의 방향만 기울임. vFold = (발톱 뿌리에서 뒤로, 옆 -1~1, 세기), 돌려주는 높이는 cm
const FOLD = `
varying vec3 vFold;
float foldLine(float d, float at, float deep, float px) { float w = max(.026, px); return -deep * .026 / w * exp(-(d - at) * (d - at) / (w * w)); }
float foldHigh() {
  float p = vFold.y, d = vFold.x - .07 * p * p, px = fwidth(vFold.x) * .8, j = .016 * sin(5. * p + 1.) , k = .02 * sin(4. * p + 3.), l = smoothstep(.5, -.3, p), r = smoothstep(-.5, .3, p);   // l, r: 옆까지 이어지지 않는 골
  float h = foldLine(d, .58 - j, .6 * r, px) + foldLine(d, 1.16 + k, .6 * l, px) + foldLine(d, 1.30 - j, 1., px) + foldLine(d, 1.45 - k, .7 * r, px) + foldLine(d, 1.60 + j, .5 * l, px);
  return h * .011 * vFold.z;
}`;
function suitInit() {
  geo.setAttribute('suitAt', new THREE.BufferAttribute(FORMS.suit.at.slice(), 4)); geo.setAttribute('suitOn', new THREE.BufferAttribute(FORMS.suit.on.slice(), 1)); geo.setAttribute('nailAt', new THREE.BufferAttribute(FORMS.suit.nail ? FORMS.suit.nail.slice() : new Float32Array(FORMS.suit.on.length).fill(-1), 1)); geo.setAttribute('foldAt', new THREE.BufferAttribute(FORMS.suit.fold ? FORMS.suit.fold.slice() : new Float32Array(3 * FORMS.suit.on.length), 3));   // nailAt: 발톱 가장자리까지의 거리(cm), 안쪽이 +
  body.material.onBeforeCompile = sh => { Object.assign(sh.uniforms, suitU);
    sh.vertexShader = sh.vertexShader.replace('#include <common>', '#include <common>\nattribute vec4 suitAt; attribute float suitOn; attribute float nailAt; attribute vec3 foldAt; varying vec3 vFold; varying vec4 vAt; varying float vOn; varying float vNail;').replace('#include <begin_vertex>', '#include <begin_vertex>\nvAt = suitAt; vOn = suitOn; vNail = nailAt; vFold = foldAt;');
    sh.fragmentShader = sh.fragmentShader.replace('#include <common>', '#include <common>\nvarying float vNail;\n' + FOLD + SUIT).replace('#include <color_fragment>', `#include <color_fragment>
{ vec2 s = suit(); float e = max(s.x, s.y), w = max(fwidth(e), .02); diffuseColor.rgb *= e < 0. ? 1. - .2 * exp(-e * e * 8.) : 1.;
  diffuseColor.rgb = mix(diffuseColor.rgb, mix(vec3(.10, .17, .30), vec3(.80, .82, .85), max(smoothstep(-w, w, s.y), 1. - smoothstep(.4, .4 + w, s.x))), smoothstep(-w, w, e));
  float n = max(fwidth(vNail), .01); diffuseColor.rgb *= mix(vec3(1.), vec3(1.16, 1.09, 1.09), smoothstep(-n, n, vNail)) * (1. - .22 * exp(-vNail * vNail * 500.)) * (1. + 9. * foldHigh()); }`).replace('#include <normal_fragment_maps>', `#include <normal_fragment_maps>
{ float g = max(.03, fwidth(vNail)), h = (foldHigh() - .012 * .03 / g * exp(-vNail * vNail / (g * g))) / 25.7; vec3 q = -vViewPosition, X = dFdx(q), Y = dFdy(q), a = cross(Y, normal), b = cross(normal, X); float D = dot(X, a) * faceDirection;
  if (abs(vFold.z) + step(-.2, vNail) > 0.) normal = normalize(abs(D) * normal - sign(D) * (dFdx(h) * a + dFdy(h) * b)); }`); };
  body.material.needsUpdate = true; suitShow();
}
function suitShow() { const s = FORMS && FORMS.suit; if (!s) return; suitU.suitC.value = s.crotch; suitU.suitT.value = s.top; suitU.suitP.value = s.peak;
  if (geo && geo.attributes.suitAt) { geo.attributes.suitAt.array.set(s.at); geo.attributes.suitOn.array.set(s.on); geo.attributes.suitAt.needsUpdate = geo.attributes.suitOn.needsUpdate = true; if (s.nail) { geo.attributes.nailAt.array.set(s.nail); geo.attributes.nailAt.needsUpdate = true; } if (s.fold) { geo.attributes.foldAt.array.set(s.fold); geo.attributes.foldAt.needsUpdate = true; } } }
