'use strict';
// ---------- IndexedDB (stores: kv, images, events) ----------
const DBP = new Promise((res, rej) => {
  const r = indexedDB.open('wheelview', 3);
  r.onupgradeneeded = ev0 => {
    const d = r.result;
    if (ev0.oldVersion < 1) {
      d.createObjectStore('kv');
      d.createObjectStore('images', { keyPath: 'image_id' });
      const ev = d.createObjectStore('events', { keyPath: 'uuid' });
      ev.createIndex('synced', 'synced'); ev.createIndex('image_id', 'image_id');
    }
    if (ev0.oldVersion < 2) d.createObjectStore('auto', { keyPath: 'image_id' });   // machine suggestions, cached with review batches
    if (ev0.oldVersion < 3) d.createObjectStore('auto11', { keyPath: 'image_id' }); // v1.1 attribute suggestions (Attributes pass)
  };
  r.onsuccess = () => res(r.result); r.onerror = () => rej(r.error);
});
async function tx(store, mode, fn) {
  const d = await DBP;
  return new Promise((res, rej) => {
    const t = d.transaction(store, mode); const s = t.objectStore(store); let out;
    Promise.resolve(fn(s)).then(v => out = v);
    t.oncomplete = () => res(out); t.onerror = () => rej(t.error);
  });
}
const req = r => new Promise((res, rej) => { r.onsuccess = () => res(r.result); r.onerror = () => rej(r.error); });
const kvGet = k => tx('kv', 'readonly', s => req(s.get(k)));
const kvSet = (k, v) => tx('kv', 'readwrite', s => { s.put(v, k); });
const allOf = store => tx(store, 'readonly', s => req(s.getAll()));

// ---------- state ----------
const S = { schema: null, annotator: null, device: null, images: [], idx: 0, mine: {}, row: 0, exclMode: false, bboxMode: false, syncing: false,
  mode: 'label', order: 'lowconf', auto: {}, auto11: {}, armed: null, faces: true,
  filter: {}, basis: 'human', fmatch: null, fsrc: '', fcounts: null, ftotal: null, fopen: false,
  history: null, editAny: false };   // filter: {key: [values]}; fmatch: Set of matching ids in the queue (null = no filter)   // mode 'attr': v1.1 Attributes pass   // faces: show the blur detector's face boxes (review mode)   // mode: 'label' | 'review' (Review auto labels)
const RISK = { child: 'likely child', clinical_setting: 'likely clinical setting', not_a_photo: 'likely not a photo' };   // need a 2nd 'a' press
const $ = id => document.getElementById(id);
const _fetch = window.fetch.bind(window);
window.fetch = async (...a) => { const r = await _fetch(...a); if (r.status === 401) { location.href = '/unlock.html'; throw new Error('locked'); } return r; };
const uuid = () => (crypto.randomUUID ? crypto.randomUUID() : 'xxxxxxxx-xxxx-4xxx-yxxx-xxxxxxxxxxxx'.replace(/[xy]/g, c => { const r = Math.random() * 16 | 0; return (c == 'x' ? r : (r & 3 | 8)).toString(16); }));
const slug = s => s.trim().toLowerCase().replace(/[^a-z0-9._-]+/g, '-').replace(/^[-.]+|[-.]+$/g, '').slice(0, 40);

// Renamed option values (schema.value_aliases, e.g. device_type 'lookalike' -> 'ambiguous'): old events keep their
// recorded value; every read maps it to the canonical option so old and new labels merge.
const canon = (f, v) => (typeof v === 'string' && S.schema?.value_aliases?.[f]?.[v]) || v;
function foldMine(events) {   // latest value per (image, field) for this annotator; ts then uuid
  const m = {};
  for (const e of events) {
    if (e.annotator !== S.annotator || !['label','correction'].includes(e.kind)) continue;
    const im = m[e.image_id] ||= {}; const k = [e.ts, e.uuid];
    const cur = im[e.field];
    if (!cur || k[0] > cur.k[0] || (k[0] === cur.k[0] && k[1] > cur.k[1])) im[e.field] = { v: canon(e.field, e.value), k, n: (cur?.n || 0) + 1 }; else cur.n++;
  }
  return m;
}
async function refreshMine() { S.mine = foldMine(await allOf('events')); }
const val = (img, f) => {
  if (S.editAny && S.history?.status?.fields?.[f] && S.history.status.fields[f][1] !== 'missing') {
    const v = S.history.status.fields[f][0];
    return f === 'exclude' && v === 'none' ? '' : v;
  }
  // this annotator's latest label/correction wins for the form
  if (S.mine[img]?.[f] && S.mine[img][f].v !== undefined) return S.mine[img][f].v;
  // otherwise show the latest saved value from any annotator (batch context)
  const im = (cur()?.image_id === img ? cur() : S.images.find(x => x.image_id === img));
  if (im?.context && im.context[f] != null && im.context[f] !== '') return im.context[f];
  return S.mine[img]?.[f]?.v;
};
// Label/review: v1.0 fields (+ device_use_case and also_in_v10_pass extras inserted by FL).
// Attributes mode: EVERY live schema field is an editable button row (device_use_case, then device_type,
// occupied, propulsion, occlusion, viewpoint, setting, then control/subtype/drive). Never a
// read-only summary of core labels. Dependent fields still honor show_when.
const MODEF = () => S.mode === 'attr' ? S.schema.fields.slice() : S.schema.fields.filter(f => !f.since);
function parentVal(im, p) {   // {v, model}: human value (mine, then v1.0 context) or, failing that, the model's guess
  const id = im.image_id, mv = val(id, p);
  if (mv != null && mv !== '') return { v: mv, model: false };
  if (im.context?.[p]) return { v: im.context[p], model: false };
  const s = p === 'device_type' ? (S.mode === 'review' ? S.auto[id]?.suggestions?.device_type : S.mode === 'attr' ? im.auto_device : null) ?? (S.mode === 'label' && S.schema.prefill[im.proposed_class]?.device_type ? { value: S.schema.prefill[im.proposed_class].device_type } : null)
    : autoSug(im, p);
  return s?.value ? { v: canon(p, s.value), model: true } : { v: null, model: false };
}
function shown(im, f) {
  if (!f.show_when) return true;
  return Object.entries(f.show_when).every(([p, ok]) => ok.includes(parentVal(im, p).v));
}
function optsFor(im, f) { const ob = f.options_by_parent; if (!ob) return f.options; const pv = parentVal(im, f.depends_on).v; return ob[pv] || f.options; }
function FL(im = cur()) {   // fields shown for image `im` (null: every field of the mode)
  let F = MODEF();
  if (S.mode !== 'attr') {
    const use = S.schema.fields.find(f => f.name === 'device_use_case');
    const extra = S.schema.fields.filter(f => f.also_in_v10_pass && f.name !== 'device_use_case');
    const at = F.findIndex(f => f.name === 'device_type');
    F = [...(use ? [use] : []), ...F.slice(0, at + 1), ...extra, ...F.slice(at + 1)];
  }
  return im ? F.filter(f => shown(im, f)) : F;
}
const isMulti = f => !!f.multi;
// after a number key: go to the next row, but in label/review skip the optional v1.1 extras (chair subtype, drive
// wheels) so the v1.0 key sequence is unchanged; reach them with the arrow keys or a tap (they sit right below).
function nextRow(f) {
  const F = FL(); let j = F.findIndex(x => x.name === f.name); if (j < 0) return Math.min(S.row, F.length - 1);
  j++; if (S.mode !== 'attr' && !f.also_in_v10_pass) while (j < F.length && F[j].also_in_v10_pass) j++;
  return Math.max(0, Math.min(j, F.length - 1));
}
const hasVal = v => Array.isArray(v) ? v.length > 0 : v != null;
const STATUS = () => S.mode === 'attr' ? '_status_v11' : '_status';
const ORDK = { label: 'order', review: 'rorder', attr: 'aorder' };

function prov(image_id, field) {   // review mode: every human edit carries "model-suggested" provenance
  if (S.mode === 'attr') {          // Attributes pass: record what the hint said when the human chose a value
    const a = S.auto11[image_id], sg = a?.suggestions?.[field]; if (!sg) return {};
    const sv = Array.isArray(sg.value) ? sg.value.slice(0, 12) : sg.value;
    return { source: 'auto_attr', model_tag: sg.model_tag || a.model_tag, suggested: sv, confidence: typeof sg.confidence === 'number' ? sg.confidence : null };
  }
  const a = S.mode === 'review' && S.auto[image_id]; if (!a) return {};
  let sv = null, cf = null;
  if (a.suggestions?.[field]) { sv = canon(field, a.suggestions[field].value); cf = a.suggestions[field].confidence; }
  else if (field === 'face_blur_missed') { sv = (a.flags || []).includes('visible_face'); cf = a.screening?.visible_face ?? null; }
  return { source: 'auto_review', model_tag: a.model_tag, suggested: sv, confidence: cf };
}
async function emit(field, value, image_id) {
  image_id ||= cur().image_id;
  const existing = resolvedVal(image_id, field);
  // append-only correction when a saved value already exists (any annotator), or when opened via Go-to
  // handoff mode (schema.handoff_mode): always a plain label under this annotator, never a global correction of someone else's value
  const useCorr = !S.schema.handoff_mode && (!!S.editAny || (existing !== undefined && existing !== null));
  let extra = useCorr ? {} : prov(image_id, field);
  if (useCorr) {
    const prev = resolvedVal(image_id, field), who = resolvedWho(image_id, field);
    if (prev !== undefined) extra = { previous: prev, previous_by: who || '' };
  }
  const e = { uuid: uuid(), image_id, annotator: S.annotator, field, value, ts: new Date().toISOString(), device_id: S.device,
              kind: useCorr ? 'correction' : 'label', ...extra, synced: 0 };
  await tx('events', 'readwrite', s => { s.put(e); });
  const im = S.mine[image_id] ||= {}; im[field] = { v: value, k: [e.ts, e.uuid], n: (im[field]?.n || 0) + 1 };
  if (useCorr && S.history) {   // keep the on-screen history in sync before the next pull
    S.history.events = (S.history.events || []).concat([{ annotator: S.annotator, field, value, ts: e.ts, kind: 'correction', ...extra }]);
  }
  render(); updQueue(); scheduleSync(800);
}
function resolvedVal(id, field) {
  const st = S.history?.status?.fields?.[field];
  if (st && st[1] !== 'missing') return st[0] === 'none' && field === 'exclude' ? '' : st[0];
  if (S.mine[id]?.[field] && S.mine[id][field].v !== undefined) return S.mine[id][field].v;
  const im = (cur()?.image_id === id ? cur() : S.images.find(x => x.image_id === id));
  if (im?.context && im.context[field] != null && im.context[field] !== '') return im.context[field];
  return undefined;
}
function resolvedWho(id, field) {
  const st = S.history?.status?.fields?.[field];
  if (st && st[1] === 'corrected') return 'corr';
  if (st && st[1] === 'adjudicated') return 'adj';
  if (st && st[2]) return Object.keys(st[2]).join('+');
  return S.history?.annotators?.join('+') || S.annotator;
}

// ---------- sync: push queued events, pull own events from other devices ----------
let syncTimer = null;
function scheduleSync(ms) { clearTimeout(syncTimer); syncTimer = setTimeout(sync, ms); }
async function updQueue() {
  const n = await tx('events', 'readonly', s => req(s.index('synced').count(0)));
  $('queue').textContent = n + ' queued'; return n;
}
function setNet() { const on = navigator.onLine; $('net').textContent = on ? 'online' : 'offline'; $('net').className = 'pill ' + (on ? 'on' : 'off'); }
async function sync() {
  if (S.syncing || !S.annotator) return; S.syncing = true;
  try {
    const q = await tx('events', 'readonly', s => req(s.index('synced').getAll(0)));
    for (let i = 0; i < q.length; i += 500) {
      const chunk = q.slice(i, i + 500).map(({ synced, ...e }) => e);
      const r = await fetch('/api/events', { method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify({ events: chunk }) });
      if (!r.ok) throw new Error('push ' + r.status);
      const j = await r.json(); const ok = new Set([...j.accepted, ...j.duplicate]);
      const bad = new Map(j.rejected.map(x => [x.uuid, x.reason]));
      await tx('events', 'readwrite', s => { for (const e of q.slice(i, i + 500)) { if (ok.has(e.uuid)) s.put({ ...e, synced: 1 }); else if (bad.has(e.uuid)) s.put({ ...e, synced: -1, error: bad.get(e.uuid) }); } });
    }
    let since = (await kvGet('last_seq_' + S.annotator)) || 0, newImgs = new Map();
    const v11f = new Set(S.schema.fields.filter(f => f.since === '1.1').map(f => f.name).concat(['_status_v11']));
    for (;;) {
      const r = await fetch(`/api/events?annotator=${encodeURIComponent(S.annotator)}&since=${since}`);
      if (!r.ok) throw new Error('pull ' + r.status);
      const j = await r.json(); if (!j.events.length) break;
      await tx('events', 'readwrite', s => { for (const { seq, ...e } of j.events) s.put({ ...e, synced: 1 }); });
      j.events.forEach(e => newImgs.set(e.image_id, (newImgs.get(e.image_id) ?? true) && v11f.has(e.field))); since = j.max_seq; await kvSet('last_seq_' + S.annotator, since);
    }
    const known = new Set(S.images.map(i => i.image_id));
    for (const [id, attrOnly] of newImgs) if (!known.has(id)) {      // labelled on another device -> make it correctable here
      const r = await fetch('/api/images/' + id); if (r.ok) { const m = await r.json(); await addImages([m], attrOnly ? 'attr' : 'label'); }
    }
    await refreshMine(); render();
    $('net').title = 'last sync ' + new Date().toLocaleTimeString();
  } catch (err) { console.warn('sync failed (will retry)', err); }
  finally { S.syncing = false; updQueue(); }
}
window.addEventListener('online', () => { setNet(); sync(); });
window.addEventListener('offline', setNet);
setInterval(() => { if (navigator.onLine) sync(); }, 15000);   // periodic retry

// ---------- batch ----------
async function addImages(list, mode = 'label') {
  if (mode === true) mode = 'review';
  const k = ORDK[mode] || 'order';
  const have = new Map((await allOf('images')).map(h => [h.image_id, h]));
  let ord = Math.max(-1, ...[...have.values()].map(h => h[k] ?? -1)) + 1;
  await tx('images', 'readwrite', s => {
    for (const { auto, auto11, ...m } of list) {
      const h = have.get(m.image_id);
      // existing records get fresh metadata (e.g. a face-blurred copy now exists) but keep their queue positions
      if (!h) s.put({ ...m, annotator: S.annotator, [k]: ord++ });
      else s.put({ ...h, ...m, [k]: h[k] ?? ord++ });
    }
  });
  if (mode === 'review') await tx('auto', 'readwrite', s => { for (const m of list) if (m.auto) s.put(m.auto); });
  if (mode === 'attr') await tx('auto11', 'readwrite', s => { for (const m of list) if (m.auto11) s.put(m.auto11); });
  await loadImages(); if (S.fmatch) applyFilter(false);
  if ('caches' in window) { const c = await caches.open('wv-img-v2'); for (const m of list) { try { if (!(await c.match(m.img))) await c.add(m.img); } catch (e) { } } }
}
async function loadImages() {
  const k = ORDK[S.mode] || 'order';
  S.images = (await allOf('images')).filter(i => i.annotator === S.annotator && i[k] !== undefined).sort((a, b) => a[k] - b[k]);
  if (S.mode === 'review') { S.auto = {}; for (const a of await allOf('auto')) S.auto[a.image_id] = a; }
  if (S.mode === 'attr') { S.auto11 = {}; for (const a of await allOf('auto11')) S.auto11[a.image_id] = a; }
}
async function getAttrBatch() {
  $('btnBatch').disabled = true;
  try {
    const r = await fetch(`/api/attr/assign?annotator=${encodeURIComponent(S.annotator)}&n=30`);
    if (r.status === 404) { alert('This server has no Attributes pass yet (it needs the v1.1 update and a restart).'); $('btnBatch').disabled = false; return; }
    if (r.status === 503) { alert((await r.json()).detail); $('btnBatch').disabled = false; return; }
    if (!r.ok) throw new Error(r.status); const j = await r.json();
    if (!j.images.length) alert('No images need v1.1 attributes from you right now (images enter this pass after their v1.0 labels).');
    await addImages(j.images, 'attr'); firstOpen(); render();
  } catch (e) { alert('Could not fetch an attributes batch (offline?). You can keep labelling what is already cached.'); }
  $('btnBatch').disabled = false;
}
async function getBatch() {
  if (S.mode === 'review') return getReviewBatch();
  if (S.mode === 'attr') return getAttrBatch();
  $('btnBatch').disabled = true;
  try {
    const r = await fetch(`/api/assign?annotator=${encodeURIComponent(S.annotator)}&n=30`);
    if (r.status === 503) { alert((await r.json()).detail); $('btnBatch').disabled = false; return; }
    if (!r.ok) throw new Error(r.status); const j = await r.json(); await addImages(j.images);
    if (S.idx >= S.images.length) S.idx = 0; render();
  } catch (e) { alert('Could not fetch a batch (offline?). You can keep labelling what is already cached.'); }
  $('btnBatch').disabled = false;
}

async function getReviewBatch() {
  $('btnBatch').disabled = true;
  try {
    const r = await fetch(`/api/review/assign?annotator=${encodeURIComponent(S.annotator)}&n=30&order=${S.order}`);
    if (r.status === 404) { alert('No machine suggestions on this server yet. (If the server was just updated, it needs a restart.)'); $('btnBatch').disabled = false; return; }
    if (r.status === 503) { alert((await r.json()).detail); $('btnBatch').disabled = false; return; }
    if (!r.ok) throw new Error(r.status); const j = await r.json(); await addImages(j.images, true);
    firstOpen(); render();
  } catch (e) { alert('Could not fetch a review batch (offline?). You can keep reviewing what is already cached.'); }
  $('btnBatch').disabled = false;
}
const isDone = id => val(id, STATUS()) === 'done';
function firstOpen() { const i = S.images.findIndex(m => !isDone(m.image_id)); S.idx = i < 0 ? Math.min(S.idx, Math.max(0, S.images.length - 1)) : i; }
function hashKey(s) { let h = 2166136261; for (const c of s) h = Math.imul(h ^ c.charCodeAt(0), 16777619); return h >>> 0; }
async function reorder() {   // re-sort the cached, not-yet-done review queue by the chosen order (done ones stay first)
  const conf = m => S.auto[m.image_id]?.suggestions?.device_type?.confidence ?? 1;
  const key = { lowconf: m => [conf(m), hashKey(m.image_id)], wheelchair: m => [m.proposed_class === 'wheelchair_unspecified' ? 0 : 1, conf(m)], random: m => [hashKey(m.image_id + S.device), 0] }[S.order];
  const done = S.images.filter(m => isDone(m.image_id)), open = S.images.filter(m => !isDone(m.image_id));
  open.sort((a, b) => { const x = key(a), y = key(b); return x[0] - y[0] || x[1] - y[1]; });
  const list = [...done, ...open];
  await tx('images', 'readwrite', s => { list.forEach((m, i) => s.put({ ...m, rorder: i })); });
  await loadImages(); firstOpen(); render();
}
async function setMode(m) {
  S.mode = m; S.images = []; S.idx = 0; S.exclMode = false; S.armed = null; await kvSet('mode', m);
  document.body.classList.toggle('review', m === 'review'); document.body.classList.toggle('attr', m === 'attr');
  $('btnReview').classList.toggle('primary', m === 'review'); $('btnReview').textContent = m === 'review' ? 'Review auto labels: ON' : 'Review auto labels';
  $('btnAttr').classList.toggle('primary', m === 'attr'); $('btnAttr').textContent = m === 'attr' ? 'Attributes v1.1: ON' : 'Attributes v1.1';
  $('rorder').hidden = m !== 'review'; S.row = 0;
  await loadImages();
  if (m === 'review') { firstOpen(); if (!S.images.length && navigator.onLine) await getReviewBatch(); }
  if (m === 'attr') { firstOpen(); if (!S.images.length && navigator.onLine) await getAttrBatch(); }
  await applyFilter(false); render();
}

// ---------- rendering ----------
const cur = () => S.images[S.idx];
function autoSug(img, f) { const s = S.mode === 'review' ? S.auto[img.image_id]?.suggestions?.[f] : S.mode === 'attr' ? S.auto11[img.image_id]?.suggestions?.[f] : null; return s ? { ...s, value: canon(f, s.value) } : s; }
function suggestion(img, f) {
  if (S.mode === 'review' || S.mode === 'attr') return autoSug(img, f)?.value ?? null;   // attr: a hint only, never saved by Done
  return S.schema.prefill[img.proposed_class]?.[f] ?? null;
}
const pct = c => Math.round((c || 0) * 100) + '%';
// suggest "face blur missed" only when the classifier sees a face that the blur pass did not cover (or no blurred copy exists)
function missSug(im) { const A = S.auto[im.image_id]; return !!A && (A.flags || []).includes('visible_face') && !(im.blurred && (im.faces || []).length); }
function rows() { return FL().map(f => f.name); }
function v10rows() { return FL().filter(f => !f.since).map(f => f.name); }   // Done / confirm-all auto-fill: v1.0 fields only
function toggleMulti(f, o) {   // multi-select: toggle one option; 'unknown' is exclusive
  const id = cur().image_id; let v = [...(val(id, f.name) || [])];
  if (v.includes(o)) v = v.filter(x => x !== o); else v = o === 'unknown' ? ['unknown'] : [...v.filter(x => x !== 'unknown'), o];
  v.sort(); emit(f.name, v.length ? v : null);
}
function render() {
  if (!S.images.length) { $('pos').textContent = 'No images yet — press "Get batch".'; $('fields').innerHTML = ''; $('img').removeAttribute('src'); return; }
  const im = cur(); const id = im.image_id;
  if ($('img').dataset.id !== id) { $('img').dataset.id = id; $('img').src = im.img; }
  if (im.image_present === false) {
    $('imgmsg').textContent = im.image_note || 'image not downloaded yet, run fetch_images';
    $('imgmsg').classList.add('missing');
  } else {
    $('imgmsg').textContent = '';
    $('imgmsg').classList.remove('missing');
  }
  const done = isDone(id), A = S.mode === 'review' ? S.auto[id] : null, A11 = S.mode === 'attr' ? S.auto11[id] : null;
  const fm = S.fmatch ? [...S.images].filter(m => S.fmatch.has(m.image_id)) : null, fi = fm ? fm.findIndex(m => m.image_id === id) : -1;
  $('fpos').innerHTML = fm ? `filter: ${fi >= 0 ? `match ${fi + 1} / ${fm.length}` : `<b>this image does not match</b> (${fm.length} match)`} in this queue` : '';
  $('pos').innerHTML = `${S.mode === 'review' ? '<span class="tag ai">REVIEW</span> ' : ''}${S.mode === 'attr' ? '<span class="tag ai">ATTRIBUTES v1.1</span> ' : ''}${S.idx + 1} / ${S.images.length} · ${id} ${done ? '<span class="tag done">done</span>' : ''} ${val(id, 'exclude') ? '<span class="tag excl">excluded</span>' : ''}`;
  const risks = A ? (A.flags || []).filter(k => RISK[k]) : [];
  $('aibanner').hidden = !A && S.mode !== 'attr';
  if (S.mode === 'attr') $('aibanner').innerHTML = `<b>Attributes pass (v1.1)</b> — Device use case, device type, occupied, propulsion, occlusion, viewpoint, setting, control and subtype are <b>editable button rows</b>, pre-selected from the latest saved values. Change any of them and press Done: a correction is appended and wins globally (earlier events are kept). Pick <b>unknown</b> when you cannot tell. ` +
    (A11 ? `Orange = machine hint (${A11.model_tag}) with its confidence; it is never saved unless you click it. ` : '') +
    `<kbd>Enter</kbd> = done once every required row has a value (including Device use case on new saves).`;
  if (A) $('aibanner').innerHTML = `<b>Machine suggestions</b> (${A.model_tag}) — orange = model's guess with its confidence; <kbd>a</kbd>/<kbd>Enter</kbd> confirms all, number keys fix a field.` +
    (risks.length ? `<div class="risk">⚠ screening: ${risks.map(k => `${RISK[k]} (${pct(A.screening[k])})`).join(', ')} — check it; exclude with <kbd>e</kbd> if true.${S.armed === id ? ' <b>Press a again to confirm anyway.</b>' : ''}</div>` : '') +
    (missSug(im) ? `<div class="risk">model sees a face (${pct(A.screening.visible_face)}) but the blur found none → "face blur missed" is pre-checked; untick (<kbd>f</kbd>) if no face is visible</div>` : '') +
    (im.blurred ? `<div class="muted">image shown face-blurred (${(im.faces || []).length} face box${(im.faces || []).length === 1 ? '' : 'es'}, <kbd>o</kbd> toggles overlay). Any face still recognisable? press <kbd>f</kbd>.</div>` : '');
  $('meta').innerHTML = `weak label: <b>${im.proposed_class || '—'}</b> · ${im.source} · ${im.license}<br><a href="${im.source_page_url}" target="_blank" rel="noopener">source page</a> · ${(im.title || '').slice(0, 80)}${['1','yes','True','true'].includes(im.needs_visual_screen) ? '<br>⚠ screen: ' + im.screen_reasons : ''}`;
  const FLs = FL(im); if (S.row >= FLs.length) S.row = Math.max(0, FLs.length - 1);
  $('fields').innerHTML = FLs.map((f, ri) => {
    const v = val(id, f.name), as = autoSug(im, f.name), sug = v === undefined ? (f.since && S.mode !== 'attr' ? as?.value ?? null : suggestion(im, f.name)) : null;
    const cls = S.mode === 'review' || S.mode === 'attr' || f.since ? 'ai' : 'sug';
    const isSel = o => isMulti(f) ? (v || []).includes(o) : v === o, isSug = o => Array.isArray(sug) ? sug.includes(o) : sug === o;
    const av = as ? (Array.isArray(as.value) ? as.value.join('+') || '—' : as.value) : '', same = as && JSON.stringify(v) === JSON.stringify(as.value);
    const dep = f.depends_on ? parentVal(im, f.depends_on) : null;
    const note = (dep?.model ? ` <small class="conf" title="shown because the model suggests ${dep.v}">(AI: ${dep.v})</small>` : '') + (f.since && S.mode !== 'attr' ? ' <small class="muted">v1.1, optional</small>' : '') + (isMulti(f) ? ' <small class="muted">multi</small>' : '');
    return `<div class="row ${ri === S.row && !S.exclMode ? 'active' : ''}" data-r="${ri}"><span class="lbl">${f.label}${note}</span>` +
      optsFor(im, f).map((o, oi) => `<span class="opt ${isSel(o) ? 'sel' : ''} ${isSug(o) ? cls : ''}" data-f="${f.name}" data-v="${o}"${isMulti(f) ? ' data-m="1"' : ''}><kbd>${oi + 1}</kbd> ${(f.option_labels && f.option_labels[o]) || o}${isSug(o) && as && typeof as.confidence === 'number' ? ` <small class="conf">${pct(as.confidence)}</small>` : ''}</span>`).join('') +
      (as ? `<span class="aiv ${v === undefined ? '' : same ? 'ok' : 'fixed'}" title="model suggestion${as.model_tag ? ' (' + as.model_tag + ')' : ''}">AI: ${av}${typeof as.confidence === 'number' ? ' ' + pct(as.confidence) : ''}${v !== undefined ? (same ? ' ✓' : ' ✎') : ''}</span>` : '') + '</div>';
  }).join('');
  const ex = val(id, 'exclude') || '';
  $('excl').innerHTML = S.schema.exclude_reasons.map((r, i) => `<span class="opt ex ${ex === r ? 'sel' : ''}" data-f="exclude" data-v="${r}">${S.exclMode ? `<kbd>${i + 1}</kbd> ` : ''}${r}</span>`).join('') +
    (ex ? ` <span class="opt" data-f="exclude" data-v="">un-exclude</span>` : '');
  $('excl').parentElement.classList.toggle('active', S.exclMode);
  const fv = val(id, 'face_blur_missed'), fs = A && fv === undefined && missSug(im);
  $('face').checked = fv === undefined ? !!fs : !!fv; $('face').parentElement.classList.toggle('ai', !!fs);
  const bb = val(id, 'bbox') || []; $('bboxinfo').textContent = bb.length + ' box(es)' + (S.bboxMode ? ' — drag on image' : '');
  $('btnBbox').classList.toggle('primary', S.bboxMode);
  const h = S.mine[id] || {}; const edits = Object.values(h).reduce((a, x) => a + x.n, 0);
  if (S.attrMsg === id) { $('hist').textContent = 'Every attribute row needs a value before Done (use "unknown" when you cannot tell).'; S.attrMsg = null; }
  else if (S.editAny && S.history?.image_id === id) {
    $('hist').textContent = (S.editAny ? 'EDIT ANY: corrections append; a correction by anyone wins globally.\n' : '') + historyText(id);
  } else if (S.mode === 'attr' || edits) {
    $('hist').textContent = (edits ? `${edits} edit event(s) by you on this image. ` : '') +
      'Any field can be changed — a correction by anyone wins globally (append-only; earlier events are kept).';
  } else $('hist').textContent = '';
  drawBoxes();
}
function drawBoxes() {
  const img = $('img'), cv = $('cv');
  cv.width = img.clientWidth; cv.height = img.clientHeight; cv.style.left = img.offsetLeft + 'px'; cv.style.top = img.offsetTop + 'px';
  cv.style.pointerEvents = S.bboxMode ? 'auto' : 'none';
  const g = cv.getContext('2d'); g.clearRect(0, 0, cv.width, cv.height); g.lineWidth = 2; g.strokeStyle = '#ffcc00';
  for (const [x, y, w, h] of (S.images.length ? val(cur().image_id, 'bbox') || [] : [])) g.strokeRect(x * cv.width, y * cv.height, w * cv.width, h * cv.height);
  const A = S.mode === 'review' && S.images.length ? S.auto[cur().image_id] : null;
  const fim = S.images.length ? cur() : null;
  if (S.mode === 'review' && S.faces && fim?.faces?.length) {   // blur detector's face boxes: thin magenta, score label
    g.save(); g.setLineDash([2, 3]); g.lineWidth = 1.5; g.strokeStyle = '#e0119d'; g.fillStyle = '#e0119d'; g.font = '10px system-ui';
    for (const [x, y, w, h, s] of fim.faces) { g.strokeRect(x * cv.width, y * cv.height, w * cv.width, h * cv.height); g.fillText(`face ${pct(s)}`, x * cv.width, y * cv.height - 2); }
    g.restore();
  }
  if (A?.boxes?.length && !(val(cur().image_id, 'bbox') || []).length) {   // model boxes: dashed orange, saved only with Shift+B
    g.save(); g.setLineDash([6, 4]); g.strokeStyle = '#ff8c00'; g.fillStyle = '#ff8c00'; g.font = '12px system-ui';
    for (const b of A.boxes) { const [x, y, w, h] = b.box; g.strokeRect(x * cv.width, y * cv.height, w * cv.width, h * cv.height); g.fillText(`${b.label} ${pct(b.score)}`, x * cv.width + 3, y * cv.height + 13); }
    g.restore();
  }
  if (drag) { g.strokeStyle = '#00e5ff'; g.strokeRect(drag.x0, drag.y0, drag.x1 - drag.x0, drag.y1 - drag.y0); }
}
let drag = null;
$('cv').addEventListener('pointerdown', e => { if (!S.bboxMode) return; drag = { x0: e.offsetX, y0: e.offsetY, x1: e.offsetX, y1: e.offsetY }; });
$('cv').addEventListener('pointermove', e => { if (drag) { drag.x1 = e.offsetX; drag.y1 = e.offsetY; drawBoxes(); } });
$('cv').addEventListener('pointerup', () => {
  if (!drag) return; const cv = $('cv'); const d = drag; drag = null;
  const x = Math.min(d.x0, d.x1) / cv.width, y = Math.min(d.y0, d.y1) / cv.height, w = Math.abs(d.x1 - d.x0) / cv.width, h = Math.abs(d.y1 - d.y0) / cv.height;
  if (w > 0.01 && h > 0.01) emit('bbox', [...(val(cur().image_id, 'bbox') || []), [x, y, w, h].map(v => Math.round(v * 1e4) / 1e4)]); else drawBoxes();
});
$('img').addEventListener('load', drawBoxes); window.addEventListener('resize', drawBoxes);
$('img').addEventListener('error', () => { $('imgmsg').textContent = 'image not downloaded yet, run fetch_images'; $('imgmsg').classList.add('missing'); });
$('img').addEventListener('load', () => { const im = (typeof cur === 'function' && S.images.length) ? cur() : null; if (im && im.image_present === false) { $('imgmsg').textContent = im.image_note || 'image not downloaded yet, run fetch_images'; $('imgmsg').classList.add('missing'); } else { $('imgmsg').textContent = ''; $('imgmsg').classList.remove('missing'); } });

// ---------- actions ----------
const inF = m => !S.fmatch || S.fmatch.has(m.image_id);
function go(d) {   // with a filter: step through matching images only
  if (!S.images.length) return;
  if (S.fmatch) { let i = S.idx + d; while (i >= 0 && i < S.images.length && !inF(S.images[i])) i += d; if (i >= 0 && i < S.images.length) S.idx = i; }
  else S.idx = Math.max(0, Math.min(S.images.length - 1, S.idx + d));
  S.exclMode = false;
  // leaving an Edit-any image clears correction mode unless we jump again
  if (S.editAny && S.history && S.images[S.idx]?.image_id !== S.history.image_id) { S.editAny = false; S.history = null; }
  render();
}
async function confirmAll() {   // review mode: accept every remaining suggestion as MY label (with provenance), then done
  const im = cur(); if (!im) return; const id = im.image_id, A = S.auto[id];
  if (!A) return done();
  const risks = (A.flags || []).filter(k => RISK[k]);
  if (risks.length && !val(id, 'exclude') && S.armed !== id) { S.armed = id; render(); return; }   // screening flag: 2nd press needed
  S.armed = null;
  if (!val(id, 'exclude')) {
    if (S.schema.fields.some(f => f.name === 'device_use_case') && !hasVal(val(id, 'device_use_case'))) {
      const FLs = FL(im); S.row = Math.max(0, FLs.findIndex(f => f.name === 'device_use_case')); S.attrMsg = id;
      render();
      $('hist').textContent = 'Device use case is required on new saves (Specialized / Standard / Unknown).';
      return;
    }
    if (!S.schema.handoff_mode) for (const f of v10rows()) { const s = canon(f, A.suggestions?.[f]?.value); if (val(id, f) === undefined && s != null) await emit(f, s); }
    if (val(id, 'face_blur_missed') === undefined && missSug(im)) await emit('face_blur_missed', true);
  }
  if (val(id, 'exclude') === undefined) await emit('exclude', '');
  await emit('_status', 'done');
  const nx = S.images.findIndex((m, i) => i > S.idx && !isDone(m.image_id) && inF(m));
  if (nx >= 0) { S.idx = nx; S.exclMode = false; render(); } else if (S.idx < S.images.length - 1) go(1); else render();
}
async function acceptBoxes() {
  const A = S.auto[cur()?.image_id]; if (!A?.boxes?.length) return;
  emit('bbox', A.boxes.map(b => b.box));
}
async function doneAttr() {   // Attributes pass: no auto-fill; every visible row (core + v1.1) must have a value
  const im = cur(); if (!im) return; const id = im.image_id;
  const miss = rows().findIndex(f => !hasVal(val(id, f)));
  if (miss >= 0 && !val(id, 'exclude')) { S.row = miss; S.attrMsg = id; render(); return; }
  await emit('_status_v11', 'done');
  const nx = S.images.findIndex((m, i) => i > S.idx && !isDone(m.image_id) && inF(m));
  if (nx >= 0) { S.idx = nx; S.exclMode = false; render(); } else if (S.idx < S.images.length - 1) go(1); else render();
}
async function done() {
  if (S.mode === 'attr') return doneAttr();
  if (S.mode === 'review' && S.auto[cur()?.image_id]) return confirmAll();
  const im = cur(); if (!im) return; const id = im.image_id;
  if (!val(id, 'exclude')) {
    if (S.schema.fields.some(f => f.name === 'device_use_case') && !hasVal(val(id, 'device_use_case'))) {
      const FLs = FL(im); S.row = Math.max(0, FLs.findIndex(f => f.name === 'device_use_case')); S.attrMsg = id;
      render();
      $('hist').textContent = 'Device use case is required on new saves (Specialized / Standard / Unknown).';
      return;
    }
    if (!S.schema.handoff_mode) for (const f of v10rows()) { const s = suggestion(im, f); if (val(id, f) === undefined && s != null) await emit(f, s); }   // handoff: never save model suggestions as labels
  }
  if (val(id, 'exclude') === undefined) await emit('exclude', '');
  await emit('_status', 'done');
  if (S.idx < S.images.length - 1) go(1); else render();
}
$('fields').addEventListener('click', e => {
  const o = e.target.closest('.opt'); if (!o) return; S.row = +o.closest('.row').dataset.r;
  if (o.dataset.m) return toggleMulti(S.schema.fields.find(f => f.name === o.dataset.f), o.dataset.v);
  emit(o.dataset.f, val(cur().image_id, o.dataset.f) === o.dataset.v ? null : o.dataset.v);
});
$('excl').addEventListener('click', e => { const o = e.target.closest('.opt'); if (o) { S.exclMode = false; emit('exclude', o.dataset.v); } });
$('face').addEventListener('change', e => emit('face_blur_missed', e.target.checked));
$('btnBbox').onclick = () => { S.bboxMode = !S.bboxMode; render(); };
$('btnBboxClear').onclick = () => emit('bbox', []);
$('btnPrev').onclick = () => go(-1); $('btnNext').onclick = () => go(1); $('btnDone').onclick = done;
$('btnSync').onclick = sync; $('btnBatch').onclick = getBatch; $('btnHelp').onclick = () => $('help').showModal();
$('btnReview').onclick = () => setMode(S.mode === 'review' ? 'label' : 'review');
$('btnAttr').onclick = () => setMode(S.mode === 'attr' ? 'label' : 'attr');
$('rorder').onchange = async e => { S.order = e.target.value; e.target.blur(); await kvSet('order', S.order); reorder(); };
$('btnLogout').onclick = async () => { await kvSet('annotator', null); location.reload(); };
$('btnJump').onclick = () => openImage($('jump').value);
$('jump').addEventListener('keydown', e => { if (e.key === 'Enter') { e.preventDefault(); openImage($('jump').value); } });

async function openImage(id) {
  id = (id || '').trim().toLowerCase();
  if (!/^(wv_\d{6}|pmma_\d{6})$/.test(id)) { alert('Enter an image id like wv_000123'); return; }
  try {
    const h = await (await fetch('/api/images/' + encodeURIComponent(id) + '/history')).json();
    if (h.blocked) { alert(id + ' is blocked/removed; open it from Removed if you need to restore it.'); return; }
    S.history = h; S.editAny = true;
    let i = S.images.findIndex(m => m.image_id === id);
    if (i < 0) {
      const meta = { image_id: id, img: h.img, title: h.title, creator: h.creator, license: h.license,
                     source_page_url: h.source_page_url, proposed_class: h.proposed_class, annotator: S.annotator, ord_label: S.images.length };
      await tx('images', 'readwrite', s => { s.put(meta); });
      S.images.push(meta); i = S.images.length - 1;
    }
    // seed mine from resolved status so the form shows current values
    const im = S.mine[id] ||= {};
    for (const [f, trip] of Object.entries(h.status?.fields || {})) {
      if (trip[1] === 'missing') continue;
      const v = f === 'exclude' && trip[0] === 'none' ? '' : trip[0];
      if (im[f] === undefined) im[f] = { v, k: ['', ''], n: 0 };
    }
    if (h.status?.face_blur_missed && im.face_blur_missed === undefined) im.face_blur_missed = { v: true, k: ['',''], n: 0 };
    S.idx = i; $('list').hidden = true; $('main').hidden = false; render();
  } catch (e) { alert('Could not open ' + id + ': ' + (e.message || e)); }
}
function historyText(id) {
  const h = S.history;
  if (!h || h.image_id !== id) return '';
  const who = (h.annotators || []).join(', ') || 'none yet';
  const lines = [`Original labelers: ${who}` + (h.in_v10_release ? ' ? in v1.0 release (correction recorded; release files unchanged)' : '')];
  const byField = {};
  for (const e of (h.events || [])) {
    if (['_status','_status_v11'].includes(e.field)) continue;
    (byField[e.field] ||= []).push(e);
  }
  for (const [f, es] of Object.entries(byField)) {
    const last = es[es.length - 1];
    const bits = es.map(e => `${e.annotator}=${Array.isArray(e.value) ? e.value.join('+') : e.value}` + (e.kind !== 'label' ? ` (${e.kind})` : '')).join(' ? ');
    lines.push(`${f}: ${bits}`);
  }
  return lines.join("\n");
}

$('btnList').onclick = () => {
  const l = $('list'); const show = l.hidden; l.hidden = !show; $('main').hidden = show;
  if (!show) return render();
  const LF = FL(null);
  l.innerHTML = '<h3>My images (click to open / correct)' + (S.fmatch ? ' — filtered' : '') + '</h3><table><tr><th>#</th><th>id</th><th>status</th>' + LF.map(f => `<th>${f.name}</th>`).join('') + '<th>exclude</th></tr>' +
    S.images.map((im, i) => inF(im) ? `<tr data-i="${i}" style="cursor:pointer"><td>${i + 1}</td><td>${im.image_id}</td><td>${val(im.image_id, STATUS()) || ''}</td>` +
      LF.map(f => { const v = val(im.image_id, f.name); return `<td>${Array.isArray(v) ? v.join('+') : v ?? ''}</td>`; }).join('') + `<td>${val(im.image_id, 'exclude') || ''}</td></tr>` : '').join('') + '</table>';
};
$('list').addEventListener('click', e => { const tr = e.target.closest('tr[data-i]'); if (tr) { S.idx = +tr.dataset.i; S.editAny = false; S.history = null; $('list').hidden = true; $('main').hidden = false; render(); } });

document.addEventListener('keydown', e => {
  if (!S.annotator || $('main').hidden || e.target.tagName === 'INPUT' && e.target.type !== 'checkbox' || e.metaKey || e.ctrlKey) return;
  const k = e.key; const id = cur()?.image_id; let handled = true;
  if (S.exclMode && /^[0-9]$/.test(k)) { S.exclMode = false; const r = k === '0' ? '' : S.schema.exclude_reasons[+k - 1]; if (r !== undefined) emit('exclude', r); else render(); }
  else if (k === 'ArrowUp') { S.row = Math.max(0, S.row - 1); S.exclMode = false; render(); }
  else if (k === 'ArrowDown') { S.row = Math.min(FL().length - 1, S.row + 1); S.exclMode = false; render(); }
  else if (/^[0-9]$/.test(k) && id) {
    const F = FL(), f = F[S.row]; if (!f) return; const O = optsFor(cur(), f);
    if (k === '0') emit(f.name, null);
    else if (O[+k - 1] && isMulti(f)) toggleMulti(f, O[+k - 1]);          // multi-select: number keys toggle, row stays
    else if (O[+k - 1]) {   // rows may appear/disappear once the value lands (e.g. subtype after "manual"): re-aim by name
      const r0 = S.row = nextRow(f);
      emit(f.name, O[+k - 1]).then(() => { if (S.row === r0) { S.row = nextRow(f); render(); } });
    }
  }
  else if (k === 'ArrowLeft' || k === 'p') go(-1);
  else if (k === 'ArrowRight' || k === 'n') go(1);
  else if (k === 'Enter') done();
  else if (k === 'a' && S.mode === 'review') confirmAll();
  else if (k === 'B' && S.mode === 'review') acceptBoxes();
  else if (k === 'r') setMode(S.mode === 'review' ? 'label' : 'review');
  else if (k === 'v') setMode(S.mode === 'attr' ? 'label' : 'attr');
  else if (k === 'o' && S.mode === 'review') { S.faces = !S.faces; render(); }
  else if (k === 'F') toggleFilterPanel();
  else if (k === 'e') { S.exclMode = !S.exclMode; render(); }
  else if (k === 'f' && id) emit('face_blur_missed', !$('face').checked); // relative to what is shown (review may pre-tick it)
  else if (k === 'b' && !e.shiftKey) { S.bboxMode = !S.bboxMode; render(); }
  else if ((k === 'Backspace' || k === 'Delete') && id) emit('bbox', []);
  else if (k === '?') $('help').showModal();
  else if (k === 'Escape') { S.exclMode = false; S.bboxMode = false; render(); }
  else handled = false;
  if (handled) e.preventDefault();
});

// ---------- filter ----------
// Same grammar as server/wvcore.parse_filter and scripts/filter_images.py: 'device_type:manual,powered;device_use_case:standard;basis:either'.
// OR within a key, AND across keys. The match set for the cached queue comes from POST /api/filter (all human labels,
// approvals, splits, synthetic/measurement facts); offline the app falls back to a local check over YOUR labels, the
// v1.0 context and cached machine suggestions (approximate; status/split/synthetic/size keys are then ignored).
// The filter lives in the URL hash (#filter=...) and localStorage, so a link reproduces it on another device.
const FKEY = 'wv_filter';
function fText() {
  const p = Object.keys(S.filter).filter(k => S.filter[k]?.length).sort().map(k => `${k}:${[...S.filter[k]].sort().join(',')}`);
  if (S.basis !== 'human') p.push('basis:' + S.basis); return p.join(';');
}
function fParse(txt) {
  const f = {}; let b = 'human';
  for (const part of (txt || '').replace(/&/g, ';').split(';')) {
    const i = part.indexOf(':'); if (i < 1) continue;
    const k = part.slice(0, i).trim(), vs = part.slice(i + 1).split(',').map(s => s.trim()).filter(Boolean);
    if (k === 'basis') { if (['human', 'model', 'either'].includes(vs[0])) b = vs[0]; } else if (vs.length) f[k] = vs;
  }
  return { f, b };
}
function fActive() { return Object.values(S.filter).some(v => v?.length); }
function fSave() {
  const t = fText(); try { localStorage.setItem(FKEY, t); } catch (e) {}
  const h = t ? '#filter=' + encodeURIComponent(t) : ''; if (location.hash !== h) history.replaceState(null, '', location.pathname + location.search + h);
}
function fLoad() {
  const m = location.hash.match(/filter=([^&]*)/); let t = m ? decodeURIComponent(m[1]) : null;
  if (t == null) try { t = localStorage.getItem(FKEY) || ''; } catch (e) { t = ''; }
  const { f, b } = fParse(t); S.filter = f; S.basis = b;
}
function fKeys() {   // {key: [values]} from the server (cached) or, offline, from the schema
  if (S.fkeys) return S.fkeys;
  const k = {}; for (const f of S.schema.fields) k[f.name] = [...f.options, '_unlabeled', '_model_only'];
  return k;
}
function localFacts(im) {   // offline approximation of wvcore.image_facts for one cached image
  const id = im.image_id, H = {}, M = {}, add = (o, f, v) => { if (v == null || v === '') return; (o[f] ||= new Set()); (Array.isArray(v) ? v : [v]).forEach(x => o[f].add(canon(f, String(x)))); };
  for (const f of S.schema.fields) { add(H, f.name, val(id, f.name)); if (!H[f.name]) add(H, f.name, im.context?.[f.name]); }
  for (const src of [S.auto[id]?.suggestions, S.auto11[id]?.suggestions]) for (const [f, s] of Object.entries(src || {})) if (!M[f]) add(M, f, s?.value);
  return { H, M };
}
function localMatch(im) {
  const { H, M } = localFacts(im);
  return Object.entries(S.filter).every(([k, want]) => {
    if (!want?.length || !S.schema.fields.some(f => f.name === k)) return true;       // pseudo keys: unknown offline
    const h = H[k] || new Set(), m = M[k] || new Set();
    const vals = S.basis === 'model' ? m : S.basis === 'either' ? new Set([...h, ...m]) : h;
    return want.some(w => w === '_unlabeled' ? !h.size : w === '_model_only' ? !h.size && m.size > 0 : vals.has(w));
  });
}
async function applyFilter(withCounts = S.fopen) {
  fSave();
  if (!fActive()) { S.fmatch = null; S.fsrc = ''; if (withCounts) await fCounts(); render(); fRender(); return; }
  const q = fText(), ids = S.images.map(m => m.image_id);
  try {
    if (!navigator.onLine) throw new Error('offline');
    const r = await fetch('/api/filter', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ q, ids, counts: false, limit: 20000 }) });
    if (!r.ok) throw new Error((await r.json().catch(() => ({}))).detail || r.status);
    const j = await r.json(); S.fmatch = new Set(j.ids); S.fsrc = 'server';
  } catch (e) { S.fmatch = new Set(S.images.filter(localMatch).map(m => m.image_id)); S.fsrc = 'local (offline: your labels + cached suggestions only)'; }
  if (S.images.length && !inF(cur())) { const i = S.images.findIndex((m, i) => i >= S.idx && inF(m)), j = S.images.findIndex(inF); S.idx = i >= 0 ? i : j >= 0 ? j : S.idx; }
  if (withCounts) await fCounts();
  render(); fRender();
}
async function fCounts() {   // dataset-wide counts for the panel (online only)
  if (!navigator.onLine) return;
  try {
    if (!S.fkeys) { const k = await (await fetch('/api/filter/keys')).json(); S.fkeys = k.keys; }
    const j = await (await fetch('/api/filter?limit=0&counts=true&q=' + encodeURIComponent(fText()))).json();
    S.fcounts = j.counts; S.fmcounts = j.match_counts; S.ftotal = j.total; S.fall = j.count;
  } catch (e) { console.warn('filter counts', e); }
}
const FLAB = { split: 'Split', approval: 'Approval (v1.0)', status_v11: 'Status v1.1', synthetic: 'Synthetic', label_source: 'Label source', excluded: 'Excluded' };
function fRender() {
  const n = Object.values(S.filter).reduce((a, v) => a + (v?.length || 0), 0);
  $('btnFilter').textContent = n ? `Filter (${n})` : 'Filter'; $('btnFilter').classList.toggle('primary', n > 0);
  const P = $('fpanel'); P.hidden = !S.fopen; if (!S.fopen) return;
  const K = fKeys(), lab = k => FLAB[k] || S.schema.fields.find(f => f.name === k)?.label || k;
  const qn = S.fmatch ? S.fmatch.size : S.images.length;
  const order = Object.keys(K).sort((a, b) => (a in FLAB) - (b in FLAB));
  P.innerHTML = `<div class="fhead"><b>Filter</b>
      <select id="fbasis" title="Field values from human labels, machine suggestions (orange), or either">
        ${['human', 'model', 'either'].map(b => `<option value="${b}" ${S.basis === b ? 'selected' : ''}>${b === 'human' ? 'human labels' : b === 'model' ? 'model suggestions' : 'human or model'}</option>`).join('')}</select>
      <button id="fclear">Clear</button><button id="fcopy" title="Copy a link that opens this filter">Copy link</button><button id="fclose">✕</button></div>
    <div class="muted">${S.fmatch ? `<b>${qn}</b> of ${S.images.length} in this queue match` : `${S.images.length} in this queue (no filter)`}${S.ftotal != null ? ` · <b>${S.fall}</b> of ${S.ftotal} dataset-wide` : ''}${S.fsrc ? ` · ${S.fsrc}` : ''}
      <br>OR within a field, AND across fields. ← / → step through matches only. <code>_unlabeled</code> = no human label; <code>_model_only</code> = only a machine suggestion.</div>` +
    order.map(k => {
      const sel = S.filter[k] || [], c = S.fcounts?.[k] || {}, mc = S.fmcounts?.[k] || {};
      return `<details ${sel.length ? 'open' : ''}><summary>${lab(k)}${sel.length ? ` <span class="fsel">${sel.join(' | ')}</span>` : ''}</summary>` +
        K[k].map(v => `<span class="chip ${sel.includes(v) ? 'sel' : ''}" data-k="${k}" data-v="${v}">${v}${c[v] != null ? ` <small>${fActive() ? (mc[v] ?? 0) + '/' : ''}${c[v]}</small>` : ''}</span>`).join('') + '</details>';
    }).join('');
}
function toggleFilterPanel(open = !S.fopen) { S.fopen = open; fRender(); if (open) fCounts().then(fRender); }
$('btnFilter').onclick = () => toggleFilterPanel();
$('fpanel').addEventListener('click', async e => {
  const c = e.target.closest('.chip');
  if (c) { const k = c.dataset.k, v = c.dataset.v, s = new Set(S.filter[k] || []); s.has(v) ? s.delete(v) : s.add(v); S.filter[k] = [...s]; if (!s.size) delete S.filter[k]; return applyFilter(true); }
  if (e.target.id === 'fclear') { S.filter = {}; S.basis = 'human'; return applyFilter(true); }
  if (e.target.id === 'fclose') return toggleFilterPanel(false);
  if (e.target.id === 'fcopy') { fSave(); try { await navigator.clipboard.writeText(location.href); e.target.textContent = 'Copied'; } catch (_) { prompt('Filter link', location.href); } }
});
$('fpanel').addEventListener('change', e => { if (e.target.id === 'fbasis') { S.basis = e.target.value; applyFilter(true); } });
window.addEventListener('hashchange', () => { if (/filter=/.test(location.hash) || !location.hash) { const before = fText(); fLoad(); if (fText() !== before) applyFilter(); } });
fLoad();

// ---------- boot ----------
async function start(name) {
  S.annotator = name; await kvSet('annotator', name);
  document.activeElement?.blur(); $('who').textContent = '👤 ' + name; $('login').hidden = true; $('main').hidden = false;
  S.order = (await kvGet('order')) || 'lowconf'; $('rorder').value = S.order;
  const m = (await kvGet('mode')) || 'label';
  await refreshMine();
  if (m === 'review' || m === 'attr') await setMode(m); else { await loadImages(); await applyFilter(false); }
  updQueue();
  if (navigator.onLine) { await sync(); if (!S.images.length) await getBatch(); }
  const want = (new URLSearchParams(location.search).get('image') || ((location.hash.match(/(?:^|[&#])image=([^&]+)/) || [])[1] || '')).trim();
  if (want) await openImage(want);
}
(async () => {
  if ('serviceWorker' in navigator) navigator.serviceWorker.register('/sw.js?v=shell-v12').catch(e => console.warn('sw', e));
  setNet();
  S.device = await kvGet('device_id'); if (!S.device) { S.device = uuid(); await kvSet('device_id', S.device); }
  const schemaOk = s => !!(s && Array.isArray(s.fields) && (s.fields.find(f => f.name === 'device_type')?.options || []).includes('manual') && (s.fields.find(f => f.name === 'device_type')?.options || []).includes('powered'));
  try {
    const r = await fetch('/api/schema', { cache: 'no-store' });
    if (!r.ok) throw new Error('schema ' + r.status);
    const s = await r.json();
    if (!schemaOk(s)) throw new Error('schema missing device_type manual/powered');
    S.schema = s; await kvSet('schema', S.schema);
  } catch (e) {
    const cached = await kvGet('schema');
    S.schema = schemaOk(cached) ? cached : S.schema;
  }
  if (!schemaOk(S.schema)) { document.body.innerHTML = '<p style="padding:20px">First load needs a connection (or a hard refresh: Ctrl+Shift+R) so the schema with device_type manual/powered can be fetched.</p>'; return; }
  const name = await kvGet('annotator');
  if (name) start(name); else { $('login').hidden = false; $('name').focus(); }
  const go = () => { const n = slug($('name').value); if (n) start(n); };
  $('btnLogin').onclick = go; $('name').addEventListener('keydown', e => { if (e.key === 'Enter') go(); });
})();
