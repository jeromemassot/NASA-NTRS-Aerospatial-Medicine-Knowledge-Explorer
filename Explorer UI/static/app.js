const PAGE_SIZE = 100;
let DATA = [], view = [], page = 0, sort = {k:'year', dir:-1}, selected = null, mode = 'table';
let BYID = new Map(), ADJ = new Map(), EXT = {}, EXT_KIND = {}, EXT_PDF = {}, FEAT = {}, TYPE_COLOR = {};
let KW_COUNT = new Map(), KW = [];  // documents per keyword; selected keywords [{text, exact}]
const hasLocalPdf = id => BYID.has(id) ? BYID.get(id).localPdf : !!(EXT_PDF[id] && EXT_PDF[id].local);
const EVENT_COLOR = '#d97706', EVENT_LABEL = 'event / proceedings (not in collection)';
const isEvent = id => EXT_KIND[id] === 'event';
const PALETTE = ['#2457c5','#e0662b','#2a9d63','#c23b5a','#8a5cd1','#c99a06','#1a9bb0','#7a5a3a','#d45fb0','#5b7d1e','#4b6584','#b04f2f'];
const OTHER_COLOR = '#5f6673';
const EXT_COLOR = '#5f6b7a', NOTFOUND_COLOR = '#b4bac4';
const EXT_LABEL = 'external document', NOTFOUND_LABEL = 'other doc not found';
// Label for a related document that is not in the collection: event, external document (PDF found) or not found.
const extLabel = id => isEvent(id) ? EVENT_LABEL : hasLocalPdf(id) ? EXT_LABEL : NOTFOUND_LABEL;
const titleOf = id => BYID.has(id) ? BYID.get(id).title : (EXT[id] || `Document ${id}`);
const $ = id => document.getElementById(id);
const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const debounce = (fn, ms=200) => { let t; return () => { clearTimeout(t); t = setTimeout(fn, ms); }; };

fetch('data.json').then(r => r.json()).then(d => {
  DATA = d.records; EXT = d.external; EXT_KIND = d.externalKind || {}; EXT_PDF = d.externalPdf || {}; FEAT = d.features || {};
  for (const r of DATA) {
    r._authors = r.authors.join('; ');
    r._all = (r.title + ' ' + r.abstract + ' ' + r._authors + ' ' + r.publication + ' ' + r.meeting).toLowerCase();
    r._kw = new Set(((FEAT[r.id] || {}).keywords || []).map(k => String(k).trim().toLowerCase()).filter(Boolean));
    for (const k of r._kw) KW_COUNT.set(k, (KW_COUNT.get(k) || 0) + 1);
    BYID.set(r.id, r);
  }
  // Undirected adjacency: a link exists if either document lists the other as related.
  const link = (a, b) => { if (!ADJ.has(a)) ADJ.set(a, new Set()); ADJ.get(a).add(b); };
  for (const r of DATA) for (const t of r.related) { link(r.id, t); link(t, r.id); }
  const tc = {}, sc = {};
  DATA.forEach(r => { tc[r.type] = (tc[r.type]||0) + 1; r.subjects.forEach(s => sc[s] = (sc[s]||0) + 1); });
  Object.entries(tc).sort((a,b) => b[1]-a[1]).forEach(([t], i) => TYPE_COLOR[t] = i < 12 ? PALETTE[i] : OTHER_COLOR);
  $('types').innerHTML = Object.entries(tc).sort((a,b) => b[1]-a[1]).map(([t,n]) =>
    `<label><span><input type="checkbox" value="${esc(t)}" checked> ${esc(t.replace(/_/g,' ').toLowerCase())}</span><span class="n">${n}</span></label>`).join('');
  $('subj').innerHTML += Object.entries(sc).sort((a,b) => b[1]-a[1]).map(([s,n]) => `<option value="${esc(s)}">${esc(s)} (${n})</option>`).join('');
  apply(); openSession(session); loadSessions(); openGrSession(grSession); loadGrSessions();
  const hash = new URLSearchParams(location.hash.slice(1));  // e.g. #graph&id=19760019711
  if (hash.has('graph')) setMode('graph');
  else if (hash.has('graphrag')) setMode('graphrag');
  if (hash.get('id')) { $('findId').value = hash.get('id'); findDocument(hash.get('id')); }
});

/* Keyword filter: each selected keyword matches exactly, or as text contained in a keyword. */
const hasKeyword = (r, k) => k.exact ? r._kw.has(k.text) : [...r._kw].some(x => x.includes(k.text));
const kwLabel = k => k.exact ? esc(k.text) : `contains “${esc(k.text)}”`;

function setKeywords(list) {
  KW = list;
  $('kwSel').innerHTML = KW.map((k, i) => `<span class="chip">${kwLabel(k)}<button data-i="${i}" title="Remove">✕</button></span>`).join('');
  $('kwMode').style.display = KW.length > 1 ? '' : 'none';
}
function addKeyword(text, exact) {
  text = text.trim().toLowerCase();
  if (!text || KW.some(k => k.text === text && k.exact === exact)) return;
  setKeywords([...KW, {text, exact}]); apply();
}

let kwSug = [], kwPos = 0;  // suggestions shown under the input, and the highlighted one
function suggestKeywords() {
  const q = $('kw').value.trim().toLowerCase();
  kwSug = []; kwPos = 0;
  if (q) {
    const hits = [...KW_COUNT].filter(([k]) => k.includes(q))
      .sort((a, b) => (b[0] === q) - (a[0] === q) || b[1] - a[1] || (a[0] < b[0] ? -1 : 1));
    if (hits.length) {
      const any = {text: q, exact: false};
      kwSug = [{...any, n: DATA.filter(r => hasKeyword(r, any)).length},
        ...hits.slice(0, 30).map(([text, n]) => ({text, exact: true, n}))];
    }
  }
  drawSuggestions();
}
function drawSuggestions() {
  const open = !!$('kw').value.trim();
  $('kwSug').style.display = open ? 'block' : 'none';
  $('kwSug').innerHTML = kwSug.map((k, i) => `<div data-i="${i}" class="${i === kwPos ? 'on' : ''}"><span>${kwLabel(k)}</span><span class="n">${k.n}</span></div>`).join('')
    || '<div>No matching keyword</div>';
  const on = $('kwSug').querySelector('.on'); if (on) on.scrollIntoView({block: 'nearest'});
}
function pickSuggestion(i) {
  const k = kwSug[i]; if (!k) return;
  $('kw').value = ''; suggestKeywords(); addKeyword(k.text, k.exact);
}

function apply() {
  const q = $('q').value.trim().toLowerCase(), qf = $('qf').value, terms = q.split(/\s+/).filter(Boolean);
  const au = $('author').value.trim().toLowerCase(), y0 = +$('y0').value || -Infinity, y1 = +$('y1').value || Infinity;
  const subj = $('subj').value, pdf = $('pdf').value, rel = $('rel').value;
  const types = new Set([...document.querySelectorAll('#types input:checked')].map(i => i.value));
  const field = r => qf === 'all' ? r._all : qf === 'authors' ? r._authors.toLowerCase() : String(r[qf]).toLowerCase();
  const kwAny = $('kwMode').value === 'any';
  view = DATA.filter(r =>
    types.has(r.type) &&
    (!terms.length || terms.every(t => field(r).includes(t))) &&
    (!KW.length || (kwAny ? KW.some(k => hasKeyword(r, k)) : KW.every(k => hasKeyword(r, k)))) &&
    (!au || r._authors.toLowerCase().includes(au)) &&
    ((y0 === -Infinity && y1 === Infinity) || (r.year != null && r.year >= y0 && r.year <= y1)) &&
    (!subj || r.subjects.includes(subj)) &&
    (!pdf || (pdf === 'local' ? r.localPdf : pdf === 'remote' ? !!r.pdfUrl : pdf === 'missing' ? (r.pdfUrl && !r.localPdf) : !r.pdfUrl)) &&
    (!rel || (rel === 'yes') === ADJ.has(r.id))
  );
  doSort(); page = 0; render(); showChatScope();
  if (mode === 'graph') buildGraph();
}

function doSort() {
  const {k, dir} = sort;
  const v = r => k === 'authors' ? r._authors : k === 'pdf' ? (r.localPdf ? 2 : r.pdfUrl ? 1 : 0) : r[k];
  view.sort((a,b) => { const x = v(a), y = v(b);
    if (x == null || x === '') return 1; if (y == null || y === '') return -1;
    return (x < y ? -1 : x > y ? 1 : 0) * dir; });
  document.querySelectorAll('th').forEach(th => th.textContent = th.textContent.replace(/ [▲▼]$/, '') + (th.dataset.k === k ? (dir > 0 ? ' ▲' : ' ▼') : ''));
}

function render() {
  const pages = Math.max(1, Math.ceil(view.length / PAGE_SIZE));
  page = Math.min(page, pages - 1);
  $('count').textContent = `${view.length.toLocaleString()} of ${DATA.length.toLocaleString()} records`;
  $('page').textContent = `${page + 1} / ${pages}`;
  $('tb').innerHTML = view.slice(page * PAGE_SIZE, (page + 1) * PAGE_SIZE).map(r => `
    <tr data-id="${esc(r.id)}" class="${selected === r.id ? 'sel' : ''}">
      <td class="small">${esc(r.id)}</td><td>${r.year ?? ''}</td>
      <td><span class="chip">${esc(r.type.replace(/_/g,' ').toLowerCase())}</span></td>
      <td class="t">${esc(r.title)}</td>
      <td class="small">${esc(r.authors.slice(0,3).join(', '))}${r.authors.length > 3 ? ` +${r.authors.length-3}` : ''}</td>
      <td>${r.localPdf ? '📄' : r.pdfUrl ? '🌐' : ''}</td></tr>`).join('');
}

function relatedHtml(id) {
  const rel = [...(ADJ.get(id) || [])].sort();
  if (!rel.length) return '';
  return `<h3>Related documents (${rel.length})</h3><ul class="rel">${rel.map(t => BYID.has(t)
    ? `<li><a href="#" data-goto="${esc(t)}">${esc(titleOf(t))}</a></li>`
    : `<li><a href="#" data-goto="${esc(t)}">${esc(titleOf(t))}</a> <span class="chip">${extLabel(t)}</span></li>`).join('')}</ul>`;
}

// Features from documents.jsonl: keywords and counts are in FEAT, facts and Q&As are fetched on demand.
const plural = (n, word) => `${n} ${word}${n === 1 ? '' : 's'}`;
function featuresHtml(id) {
  const f = FEAT[id]; if (!f) return '';
  return `${f.keywords.length ? `<h3>Keywords</h3><div>${f.keywords.map(k => `<span class="chip" data-kw="${esc(k)}" title="Filter by this keyword">${esc(k)}</span>`).join('')}</div>` : ''}
    <div class="feat" id="feat">${f.facts || f.qas ? '<p class="meta">Loading atomic facts…</p>' : ''}</div>`;
}
async function loadFeatures(id) {
  const f = FEAT[id]; if (!f || !(f.facts || f.qas)) return;
  let html;
  try {
    const res = await fetch(`features/${id}.json`);
    if (!res.ok) throw new Error(res.status);
    const d = await res.json();
    html = (d.facts.length ? `<details open><summary>Atomic facts (${d.facts.length})</summary><ol>${d.facts.map(a =>
        `<li>${esc(a.text)}<div class="topics">${esc(a.topics)}</div>${a.elements.map(e => `<span class="chip">${esc(e)}</span>`).join('')}</li>`).join('')}</ol></details>` : '') +
      (d.qas.length ? `<details><summary>Questions &amp; answers (${d.qas.length})</summary><ol>${d.qas.map(q =>
        `<li><b>${esc(q.q)}</b><br>${esc(q.a)}</li>`).join('')}</ol></details>` : '');
  } catch (e) { html = '<p class="meta">Could not load the atomic facts (is the server still running?).</p>'; }
  if (selected === id && $('feat')) $('feat').innerHTML = html;
}

function showDetail(id) {
  selected = id; render(); kick();
  const r = BYID.get(id);
  if (!r) {  // related document that is not in the collection
    $('detail').innerHTML = `<div style="text-align:right"><button id="close">✕</button></div>
      <h2>${esc(titleOf(id))}</h2><div class="meta">${esc(id)} · ${isEvent(id) ? 'event / proceedings volume — not in the collection, linked from the papers presented there'
        : hasLocalPdf(id) ? 'external document — not in the collection' : 'other doc not found — not in the collection, no PDF found'}</div>
      <p>${[`<a href="https://ntrs.nasa.gov/citations/${esc(id)}" target="_blank" rel="noopener noreferrer">NTRS record</a>`,
        EXT_PDF[id] && EXT_PDF[id].url ? `<a href="${esc(EXT_PDF[id].url)}" target="_blank" rel="noopener noreferrer">Remote PDF</a>` : '',
        hasLocalPdf(id) || (EXT_PDF[id] && EXT_PDF[id].url) ? '' : '<span class="chip">no PDF found</span>'].filter(Boolean).join(' · ')}</p>${relatedHtml(id)}`;
    $('detail').classList.add('open');
    $('close').onclick = closeDetail;
    return;
  }
  const links = [`<a href="${esc(r.recordUrl)}" target="_blank" rel="noopener noreferrer">NTRS record</a>`];
  if (r.pdfUrl) links.push(`<a href="${esc(r.pdfUrl)}" target="_blank" rel="noopener noreferrer">Remote PDF</a>`);
  $('detail').innerHTML = `<div style="text-align:right"><button id="close">✕</button></div>
    <h2>${esc(r.title)}</h2>
    <div class="meta">${esc(r.type)} · ${esc(r.date || 'no date')} · ${esc(r.id)}</div>
    <div class="meta">${esc(r.authors.join(', '))}</div>
    ${r.publication ? `<div class="meta">📰 ${esc(r.publication)}</div>` : ''}
    ${r.meeting ? `<div class="meta">🎤 ${esc(r.meeting)}</div>` : ''}
    <div>${r.subjects.map(s => `<span class="chip">${esc(s)}</span>`).join('')}</div>
    <p>${links.join(' · ')}</p>
    <p>${esc(r.abstract) || '<i>No abstract</i>'}</p>
    ${featuresHtml(r.id)}
    ${relatedHtml(r.id)}
    <details><summary>All NTRS fields</summary><dl>${Object.entries(r.raw).map(([k,v]) => `<dt>${esc(k)}</dt><dd>${esc(v)}</dd>`).join('')}
      <dt>pdf_url</dt><dd>${esc(r.pdfUrl)}</dd></dl></details>`;
  $('detail').classList.add('open');
  $('close').onclick = closeDetail;
  loadFeatures(r.id);
}

function closeDetail() {
  $('detail').classList.remove('open'); selected = null;
  if (G.shift && G.shift.to === G.tx) G.tx = G.shift.from;  // undo the shift made for the panel, unless the view moved since
  G.shift = null;
  render(); kick();
}

$('detail').addEventListener('click', e => {
  const kw = e.target.closest('[data-kw]'); if (kw) { addKeyword(kw.dataset.kw, true); return; }
  const a = e.target.closest('[data-goto]'); if (!a) return;
  e.preventDefault(); showDetail(a.dataset.goto);
  if (mode === 'graph') centerOn(a.dataset.goto);
});

function setMode(m) {
  mode = m;
  $('tabTable').classList.toggle('on', m === 'table');
  $('tabGraph').classList.toggle('on', m === 'graph');
  $('tabGraphRag').classList.toggle('on', m === 'graphrag');
  $('tabTelemetry').classList.toggle('on', m === 'telemetry');
  document.querySelector('.tablewrap').style.display = m === 'table' ? '' : 'none';
  $('split').style.display = m === 'graph' ? 'flex' : 'none';
  $('graphragWrap').style.display = m === 'graphrag' ? 'flex' : 'none';
  $('telemetryWrap').style.display = m === 'telemetry' ? 'flex' : 'none';
  if (m === 'graph') { setChatShare(chatShare); $('msgs').scrollTop = $('msgs').scrollHeight; }
  if (m === 'graphrag') {
    setGrChatShare(grChatShare);
    $('grMsgs').scrollTop = $('grMsgs').scrollHeight;
    grFit();
    grDraw();
    $('grQ').focus();
  }
  if (m === 'telemetry') loadTelemetry();
  $('pager').style.visibility = m === 'table' ? '' : 'hidden';
  if (m === 'graph') buildGraph();
}

/* ---------------- Graph / chat split ---------------- */
const CHAT_SHARE = 0.45, GRAPH_MIN = 160, CHAT_MIN = 200;  // default share of the height for the chat; minimum heights in px
let chatShare = +localStorage.getItem('chatShare') || CHAT_SHARE;

// Set the share of the height used by the chat, keeping both parts usable.
function setChatShare(share) {
  const h = $('split').clientHeight; if (!h) return;
  const px = Math.max(Math.min(CHAT_MIN, h / 2), Math.min(h - $('divider').offsetHeight - GRAPH_MIN, share * h));
  $('chat').style.height = px + 'px';
  $('divider').setAttribute('aria-valuenow', Math.round(px / h * 100));
  if (!G.userView && !G.follow) fit();  // keep the whole graph visible, unless the user zoomed or moved it
  kick();
}
function resizeChat(share) {
  setChatShare(share);
  chatShare = $('chat').offsetHeight / $('split').clientHeight; localStorage.setItem('chatShare', chatShare);
}
(() => {
  const d = $('divider'); let grab = null;  // distance between the pointer and the top of the chat
  d.addEventListener('pointerdown', e => { if (e.button) return; grab = $('chat').getBoundingClientRect().top - e.clientY; d.setPointerCapture(e.pointerId); d.classList.add('on'); });
  d.addEventListener('pointermove', e => {
    if (grab === null) return;
    const b = $('split').getBoundingClientRect(); resizeChat((b.bottom - e.clientY - grab) / b.height);
  });
  d.addEventListener('lostpointercapture', () => { grab = null; d.classList.remove('on'); });
  d.addEventListener('dblclick', () => resizeChat(CHAT_SHARE));
  d.addEventListener('keydown', e => {
    const step = {ArrowUp: .05, ArrowDown: -.05}[e.key]; if (step) { e.preventDefault(); resizeChat(chatShare + step); } });
  window.addEventListener('resize', () => setChatShare(chatShare));
})();

/* ---------------- Graph view ---------------- */
const G = {nodes: [], edges: [], idx: new Map(), adj: new Map(), pos: new Map(), chatPos: new Map(),
  scale: 1, tx: 0, ty: 0, userView: false, alpha: 0, hover: null, drag: null,
  muted: null, shift: null};  // muted: node just deselected, not highlighted again until the pointer leaves it
const chatCited = new Set();
const activePos = () => $('gChat').checked ? G.chatPos : G.pos;

function addCitedFromText(text) {
  for (const id of (text.match(/\b\d{11}\b/g) || [])) {
    if (BYID.has(id) || id in EXT) chatCited.add(id);
  }
}

function buildGraph() {
  const chatOnly = $('gChat').checked;
  const showExt = $('gExt').checked, showNbr = $('gNbr').checked, showIso = $('gIso').checked;
  $('gExt').disabled = $('gNbr').disabled = $('gIso').disabled = chatOnly;
  const kinds = new Map(), edgeMap = new Map();
  if (chatOnly) {
    for (const id of chatCited) {
      kinds.set(id, BYID.has(id) ? 'in' : (isEvent(id) ? 'event' : hasLocalPdf(id) ? 'ext' : 'notfound'));
      for (const t of ADJ.get(id) || []) {
        if (chatCited.has(t)) edgeMap.set(id < t ? id + '|' + t : t + '|' + id, [id, t]);
      }
    }
  } else {
    const inView = new Set(view.map(r => r.id));
    for (const r of view) {
      for (const t of ADJ.get(r.id) || []) {
        const kind = inView.has(t) ? 'in' : BYID.has(t) ? (showNbr ? 'nbr' : null) : (showExt ? (isEvent(t) ? 'event' : hasLocalPdf(t) ? 'ext' : 'notfound') : null);
        if (!kind) continue;
        kinds.set(r.id, 'in'); if (!kinds.has(t)) kinds.set(t, kind);
        edgeMap.set(r.id < t ? r.id + '|' + t : t + '|' + r.id, [r.id, t]);
      }
      if (showIso) kinds.set(r.id, 'in');
    }
  }
  const nodes = [], idx = new Map(), pos = activePos();
  for (const [id, kind] of kinds) {
    const rec = BYID.get(id), p = pos.get(id);
    const n = {id, kind, feat: FEAT[id], title: titleOf(id), color: rec ? TYPE_COLOR[rec.type] : EXT_COLOR,
      x: p ? p.x : NaN, y: p ? p.y : NaN, vx: 0, vy: 0, deg: 0};
    idx.set(id, nodes.length); nodes.push(n);
  }
  const edges = [], adj = new Map(nodes.map(n => [n.id, []]));
  for (const [a, b] of edgeMap.values()) {
    const s = nodes[idx.get(a)], t = nodes[idx.get(b)];
    edges.push([s, t]); s.deg++; t.deg++; adj.get(a).push(t); adj.get(b).push(s);
  }
  // Place new nodes next to an already placed neighbour; components with no placed
  // node get their own spot on a spiral (largest first), so clusters start apart.
  let fresh = 0;
  for (let pass = 0; pass < 3; pass++) for (const n of nodes) {
    if (!isNaN(n.x)) continue;
    const nb = adj.get(n.id).find(m => !isNaN(m.x));
    if (nb) { n.x = nb.x + (Math.random() - .5) * 20; n.y = nb.y + (Math.random() - .5) * 20; fresh++; }
  }
  const seen = new Set(), comps = [];
  for (const n of nodes) {
    if (!isNaN(n.x) || seen.has(n.id)) continue;
    const comp = [], stack = [n]; seen.add(n.id);
    while (stack.length) { const u = stack.pop(); comp.push(u);
      for (const v of adj.get(u.id)) if (!seen.has(v.id) && isNaN(v.x)) { seen.add(v.id); stack.push(v); } }
    comps.push(comp);
  }
  comps.sort((a, b) => b.length - a.length);
  let placed = 0, maxR = 0;
  for (const n of nodes) if (!isNaN(n.x)) maxR = Math.max(maxR, Math.hypot(n.x, n.y));
  comps.forEach((comp, i) => {
    const rc = 8 + Math.sqrt(comp.length) * 9;
    placed += (rc + 12) ** 2;
    const d = maxR + Math.sqrt(placed) * 1.15, a = i * 2.39996;  // golden angle
    const cx = i === 0 && !maxR ? 0 : Math.cos(a) * d, cy = i === 0 && !maxR ? 0 : Math.sin(a) * d;
    for (const n of comp) {
      const t = Math.random() * 2 * Math.PI, r = rc * Math.sqrt(Math.random());
      n.x = cx + Math.cos(t) * r; n.y = cy + Math.sin(t) * r; fresh++;
    }
  });
  for (const n of nodes) n.r = 3 + Math.sqrt(n.deg) * 1.6;
  Object.assign(G, {nodes, edges, idx, adj, hover: null, follow: null});
  G.alpha = fresh > nodes.length * 0.3 ? 1 : Math.max(G.alpha, fresh ? 0.4 : 0.05);
  G.userView = false;
  const inCount = nodes.filter(n => n.kind === 'in').length;
  $('gstats').textContent = chatOnly
    ? `${plural(nodes.length, 'cited doc')} · ${plural(edges.length, 'link')}`
    : `${inCount.toLocaleString()} filtered docs · ${(nodes.length - inCount).toLocaleString()} other · ${edges.length.toLocaleString()} links`;
  $('gempty').textContent = chatOnly ? 'No documents cited in the conversation yet.' : 'No links between the filtered documents.';
  $('gempty').style.display = nodes.length ? 'none' : 'flex';
  const types = [...new Set(nodes.filter(n => BYID.has(n.id)).map(n => BYID.get(n.id).type))];
  $('legend').innerHTML = types.filter(t => TYPE_COLOR[t] !== OTHER_COLOR).map(t => `<span><i style="background:${TYPE_COLOR[t]}"></i>${esc(t.replace(/_/g,' ').toLowerCase())}</span>`).join('') +
    (types.some(t => TYPE_COLOR[t] === OTHER_COLOR) ? `<span><i style="background:${OTHER_COLOR}"></i>other types</span>` : '') +
    (nodes.some(n => n.kind === 'event') ? `<span><i style="background:#fff7e6;border:2px solid ${EVENT_COLOR};border-radius:1px;transform:rotate(45deg) scale(.85)"></i>${EVENT_LABEL}</span>` : '') +
    (nodes.some(n => n.kind === 'ext') ? `<span><i style="background:#fff;border:1.5px solid ${EXT_COLOR}"></i>${EXT_LABEL}</span>` : '') +
    (nodes.some(n => n.kind === 'notfound') ? `<span><i style="background:#fff;border:1.5px dashed ${NOTFOUND_COLOR}"></i>${NOTFOUND_LABEL}</span>` : '') +
    (nodes.some(n => n.kind === 'nbr') ? `<span><i style="background:#999;opacity:.35"></i>hidden by filters</span>` : '');
  $('legend').style.display = nodes.length ? 'flex' : 'none';
  kick();
}

function tick() {
  const N = G.nodes, a = G.alpha, C = 70, REP = 260, L = 28;
  // Short-range repulsion using a spatial grid (keeps it fast with thousands of nodes).
  const grid = new Map(), key = (gx, gy) => gx * 100003 + gy;
  for (const n of N) { n.gx = Math.floor(n.x / C); n.gy = Math.floor(n.y / C);
    const k = key(n.gx, n.gy); (grid.get(k) || grid.set(k, []).get(k)).push(n); }
  for (const n of N) for (let dx = -1; dx <= 1; dx++) for (let dy = -1; dy <= 1; dy++) {
    const cell = grid.get(key(n.gx + dx, n.gy + dy)); if (!cell) continue;
    for (const m of cell) {
      if (m === n) continue;
      let ex = n.x - m.x, ey = n.y - m.y, d2 = ex * ex + ey * ey;
      if (d2 > C * C) continue;
      if (d2 < 1) { ex = Math.random() - .5; ey = Math.random() - .5; d2 = 1; }
      const f = REP * a / (d2 * Math.sqrt(d2)) ;
      n.vx += ex * f; n.vy += ey * f;
    }
  }
  for (const [s, t] of G.edges) {
    const ex = t.x - s.x, ey = t.y - s.y, d = Math.sqrt(ex * ex + ey * ey) || 1;
    const f = (d - L) / d * 0.08 * a;
    s.vx += ex * f; s.vy += ey * f; t.vx -= ex * f; t.vy -= ey * f;
  }
  for (const n of N) {
    n.vx -= n.x * 0.004 * a; n.vy -= n.y * 0.004 * a;
    if (G.drag && G.drag.node === n) { n.vx = n.vy = 0; continue; }
    n.vx *= 0.6; n.vy *= 0.6;
    n.x += Math.max(-30, Math.min(30, n.vx)); n.y += Math.max(-30, Math.min(30, n.vy));
  }
  const pos = activePos();
  for (const n of N) pos.set(n.id, {x: n.x, y: n.y});
  G.alpha *= 0.985;
}

function fit() {
  const c = $('gc'), w = c.clientWidth, h = c.clientHeight;
  if (!G.nodes.length || !w) return;
  let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
  for (const n of G.nodes) { x0 = Math.min(x0, n.x); y0 = Math.min(y0, n.y); x1 = Math.max(x1, n.x); y1 = Math.max(y1, n.y); }
  G.scale = Math.min(4, (w - 60) / (x1 - x0 + 20), (h - 60) / (y1 - y0 + 20));
  G.tx = w / 2 - (x0 + x1) / 2 * G.scale; G.ty = h / 2 - (y0 + y1) / 2 * G.scale;
}

function centerOn(id) {
  const i = G.idx.get(id); if (i === undefined) return;
  G.scale = Math.max(G.scale, 1.5);
  G.follow = G.nodes[i]; follow();
  G.userView = true; kick();
}

// Keep a found node centred while the layout is still moving (until the user pans or zooms).
function follow() {
  const n = G.follow, c = $('gc'); if (!n) return;
  G.tx = c.clientWidth / 2 - n.x * G.scale; G.ty = c.clientHeight / 2 - n.y * G.scale;
}

let rafId = null;
function kick() { if (mode === 'graph' && !rafId) rafId = requestAnimationFrame(frame); }
function frame() {
  rafId = null;
  if (G.alpha > 0.005) { tick(); tick(); if (G.follow) follow(); else if (!G.userView) fit(); kick(); }
  draw();
}

function draw() {
  const c = $('gc'), ctx = c.getContext('2d'), dpr = window.devicePixelRatio || 1;
  const w = c.clientWidth, h = c.clientHeight;
  if (c.width !== Math.round(w * dpr) || c.height !== Math.round(h * dpr)) { c.width = Math.round(w * dpr); c.height = Math.round(h * dpr); }
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0); ctx.clearRect(0, 0, w, h);
  ctx.translate(G.tx, G.ty); ctx.scale(G.scale, G.scale);
  const focusId = G.hover ? G.hover.id : (G.idx.has(selected) ? selected : null);
  const focus = focusId ? new Set([focusId, ...G.adj.get(focusId).map(m => m.id)]) : null;

  ctx.lineWidth = 1 / G.scale;
  ctx.strokeStyle = focus ? 'rgba(110,120,140,.08)' : 'rgba(110,120,140,.35)';
  ctx.beginPath();
  for (const [s, t] of G.edges) if (!focus || (s.id !== focusId && t.id !== focusId)) { ctx.moveTo(s.x, s.y); ctx.lineTo(t.x, t.y); }
  ctx.stroke();
  if (focus) {
    ctx.strokeStyle = '#2457c5'; ctx.lineWidth = 1.6 / G.scale; ctx.beginPath();
    for (const [s, t] of G.edges) if (s.id === focusId || t.id === focusId) { ctx.moveTo(s.x, s.y); ctx.lineTo(t.x, t.y); }
    ctx.stroke();
  }
  for (const n of G.nodes) {
    ctx.globalAlpha = (focus && !focus.has(n.id)) ? 0.12 : n.kind === 'nbr' ? 0.35 : 1;
    ctx.beginPath();
    if (n.kind === 'event') {  // diamond
      const s = n.r * 1.35;
      ctx.moveTo(n.x, n.y - s); ctx.lineTo(n.x + s, n.y); ctx.lineTo(n.x, n.y + s); ctx.lineTo(n.x - s, n.y); ctx.closePath();
      ctx.fillStyle = '#fff7e6'; ctx.fill(); ctx.strokeStyle = EVENT_COLOR; ctx.lineWidth = 2 / G.scale; ctx.stroke();
    } else ctx.arc(n.x, n.y, n.r, 0, 2 * Math.PI);
    if (n.kind === 'event') { /* already filled and stroked above */ }
    else if (n.kind === 'ext') { ctx.fillStyle = '#fff'; ctx.fill(); ctx.strokeStyle = EXT_COLOR; ctx.lineWidth = 1.5 / G.scale; ctx.stroke(); }
    else if (n.kind === 'notfound') {
      ctx.fillStyle = '#fff'; ctx.fill(); ctx.strokeStyle = NOTFOUND_COLOR; ctx.lineWidth = 1.5 / G.scale;
      ctx.setLineDash([2 / G.scale, 2 / G.scale]); ctx.stroke(); ctx.setLineDash([]);
    }
    else { ctx.fillStyle = n.color; ctx.fill(); }
    if (n.id === selected) { ctx.strokeStyle = '#1d2330'; ctx.lineWidth = 2.5 / G.scale; ctx.stroke(); }
  }
  ctx.globalAlpha = 1;
  // Labels: hubs when zoomed in a bit, everything when zoomed in a lot, plus the focused neighbourhood.
  ctx.font = `${11 / G.scale}px system-ui, Segoe UI, sans-serif`; ctx.fillStyle = '#1d2330';
  const minDeg = G.scale > 3 ? 0 : G.scale > 1.2 ? 8 : Infinity;
  for (const n of G.nodes) {
    if (focus ? !focus.has(n.id) : n.deg < minDeg) continue;
    const label = n.title.length > 60 ? n.title.slice(0, 57) + '…' : n.title;
    ctx.fillText(label, n.x + n.r + 3 / G.scale, n.y + 4 / G.scale);
  }
}

// First click on a node: show its features in the side panel. Second click: close it and show the whole graph.
function toggleNode(n) {
  if (n.id === selected) {
    G.muted = n.id; G.hover = null; $('tip').style.display = 'none';
    closeDetail();
    return;
  }
  G.muted = null;
  showDetail(n.id);
  // The panel narrows the graph: keep the node visible, so it can be clicked again.
  const over = n.x * G.scale + G.tx - ($('gc').clientWidth - 40);
  if (over > 0) {
    const from = G.shift && G.shift.to === G.tx ? G.shift.from : G.tx;
    G.tx -= over; G.shift = {from, to: G.tx}; kick();
  }
}

function nodeAt(mx, my) {
  const x = (mx - G.tx) / G.scale, y = (my - G.ty) / G.scale;
  let best = null, bd = Infinity;
  for (const n of G.nodes) {
    const d = Math.hypot(n.x - x, n.y - y);
    if (d < n.r + 4 / G.scale && d < bd) { best = n; bd = d; }
  }
  return best;
}

(() => {
  const c = $('gc'), tip = $('tip');
  let down = null;
  const pt = e => { const b = c.getBoundingClientRect(); return [e.clientX - b.left, e.clientY - b.top]; };
  c.addEventListener('wheel', e => {
    e.preventDefault();
    const [mx, my] = pt(e), k = Math.pow(1.0015, -e.deltaY);
    const s = Math.max(0.05, Math.min(20, G.scale * k)), f = s / G.scale;
    G.tx = mx - (mx - G.tx) * f; G.ty = my - (my - G.ty) * f; G.scale = s; G.userView = true; G.follow = null; kick();
  }, {passive: false});
  c.addEventListener('mousedown', e => {
    const [mx, my] = pt(e), n = nodeAt(mx, my);
    down = {mx, my, tx: G.tx, ty: G.ty, node: n, moved: false};
    G.follow = null;
    if (n) G.drag = {node: n};
    c.style.cursor = 'grabbing';
  });
  window.addEventListener('mousemove', e => {
    if (mode !== 'graph') return;
    const [mx, my] = pt(e);
    if (down) {
      if (Math.hypot(mx - down.mx, my - down.my) > 3) down.moved = true;
      if (down.node) {
        down.node.x = (mx - G.tx) / G.scale; down.node.y = (my - G.ty) / G.scale;
        G.alpha = Math.max(G.alpha, 0.15); G.userView = true;
      } else { G.tx = down.tx + mx - down.mx; G.ty = down.ty + my - down.my; G.userView = true; }
      kick(); return;
    }
    if (e.target !== c) { if (G.hover) { G.hover = null; tip.style.display = 'none'; kick(); } return; }
    const n = nodeAt(mx, my);
    if (n && n.id === G.muted) { c.style.cursor = 'pointer'; return; }
    G.muted = null;
    if (n !== G.hover) { G.hover = n; kick(); }
    c.style.cursor = n ? 'pointer' : 'grab';
    if (n) {
      const rec = BYID.get(n.id);
      tip.innerHTML = `<b>${esc(n.title)}</b><br>${rec ? esc(rec.type.replace(/_/g,' ').toLowerCase()) + (rec.year ? ' · ' + rec.year : '') : extLabel(n.id)} · ${n.deg} link${n.deg === 1 ? '' : 's'}${n.kind === 'nbr' ? ' · hidden by filters' : ''}${hasLocalPdf(n.id) ? ' · 📄 local PDF' : ''}` +
        (n.feat ? `<br>${plural(n.feat.facts, 'atomic fact')} · ${plural(n.feat.qas, 'Q&amp;A')}${n.feat.keywords.length ? `<br><i>${esc(n.feat.keywords.join(', '))}</i>` : ''}` : '');
      tip.style.display = 'block';
      tip.style.left = Math.min(mx + 14, c.clientWidth - 370) + 'px'; tip.style.top = (my + 14) + 'px';
    } else tip.style.display = 'none';
  });
  window.addEventListener('mouseup', () => {
    if (!down) return;
    if (!down.moved) { if (down.node) toggleNode(down.node); }
    down = null; G.drag = null; c.style.cursor = 'grab'; kick();
  });
  new ResizeObserver(() => kick()).observe($('graphwrap'));
  $('gFit').onclick = () => { G.userView = false; fit(); kick(); };
  $('gRelayout').onclick = () => { activePos().clear(); buildGraph(); };
  ['gChat', 'gExt', 'gNbr', 'gIso'].forEach(id => $(id).addEventListener('change', buildGraph));
  $('tabTable').onclick = () => setMode('table');
  $('tabGraph').onclick = () => setMode('graph');
  $('tabGraphRag').onclick = () => setMode('graphrag');
  $('tabTelemetry').onclick = () => setMode('telemetry');
})();

function exportCsv() {
  const cols = DATA.length ? [...Object.keys(DATA[0].raw), 'pdf_url', 'local_pdf'] : [];
  const q = v => /[",\n\r]/.test(v) ? '"' + v.replace(/"/g, '""') + '"' : v;
  const lines = [cols.map(q).join(',')].concat(view.map(r =>
    [...Object.values(r.raw), r.pdfUrl, r.localPdf ? 'yes' : 'no'].map(v => q(String(v ?? ''))).join(',')));
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob(['﻿' + lines.join('\r\n')], {type: 'text/csv'}));
  a.download = 'ntrs-filtered.csv'; a.click();
}

['q','author','y0','y1'].forEach(id => $(id).addEventListener('input', debounce(apply)));
['qf','subj','pdf','rel','kwMode'].forEach(id => $(id).addEventListener('change', apply));
$('kw').addEventListener('input', debounce(suggestKeywords, 120));
$('kw').addEventListener('focus', suggestKeywords);
$('kw').addEventListener('blur', () => $('kwSug').style.display = 'none');
$('kw').addEventListener('keydown', e => {
  if (e.key === 'Enter') { const i = kwPos; suggestKeywords(); pickSuggestion(Math.min(i, kwSug.length - 1)); }
  else if (e.key === 'Escape') { $('kw').value = ''; suggestKeywords(); }
  else if ((e.key === 'ArrowDown' || e.key === 'ArrowUp') && kwSug.length) {
    e.preventDefault(); kwPos = (kwPos + (e.key === 'ArrowDown' ? 1 : -1) + kwSug.length) % kwSug.length; drawSuggestions();
  }
});
$('kwSug').addEventListener('mousedown', e => {  // mousedown: runs before the input loses focus
  e.preventDefault(); const d = e.target.closest('[data-i]'); if (d) pickSuggestion(+d.dataset.i); });
$('kwSel').addEventListener('click', e => {
  const b = e.target.closest('button'); if (b) { setKeywords(KW.filter((_, i) => i !== +b.dataset.i)); apply(); } });
$('types').addEventListener('change', apply);
$('typesAll').onclick = e => { e.preventDefault(); document.querySelectorAll('#types input').forEach(i => i.checked = true); apply(); };
$('typesNone').onclick = e => { e.preventDefault(); document.querySelectorAll('#types input').forEach(i => i.checked = false); apply(); };
$('reset').onclick = () => { ['q','author','y0','y1'].forEach(id => $(id).value = ''); ['subj','pdf','rel'].forEach(id => $(id).value = ''); $('qf').value = 'all';
  $('kw').value = ''; $('kwMode').value = 'all'; suggestKeywords(); setKeywords([]);
  document.querySelectorAll('#types input').forEach(i => i.checked = true); apply(); };
$('prev').onclick = () => { if (page > 0) { page--; render(); } };
$('next').onclick = () => { if ((page + 1) * PAGE_SIZE < view.length) { page++; render(); } };
$('export').onclick = exportCsv;

/* ---------------- Find a document by ID ---------------- */
function findMsg(html, err) { $('findMsg').innerHTML = html; $('findMsg').className = 'findmsg' + (err ? ' err' : ''); }

function revealInTable(id) {
  const i = view.findIndex(r => r.id === id);
  if (i < 0) return false;
  page = Math.floor(i / PAGE_SIZE); render();
  const tr = document.querySelector(`#tb tr[data-id="${id}"]`);
  if (tr) { tr.scrollIntoView({block: 'center'}); tr.classList.add('flash'); }
  return true;
}

function findDocument(input) {
  const m = String(input).match(/\d{8,}/);  // accepts a bare ID or an NTRS URL
  if (!m) { findMsg('Enter a numeric document ID (e.g. 19760019711).', true); return; }
  const id = m[0];
  if (!BYID.has(id) && !(id in EXT)) { findMsg(`No document ${esc(id)} in the collection or its related documents.`, true); return; }
  showDetail(id);
  const shown = mode === 'table' ? revealInTable(id) : G.idx.has(id);
  if (mode === 'graph' && shown) centerOn(id);
  if (shown) { findMsg(BYID.has(id) ? '' : `${esc(extLabel(id))[0].toUpperCase() + esc(extLabel(id)).slice(1)} (not in the collection).`); return; }
  // Found, but not visible in the current view: explain why and offer a way to show it.
  let why;
  if (!BYID.has(id)) why = mode === 'table' ? 'Related document not in the collection, so it has no table row.'
    : $('gChat').checked ? 'Not cited in the current conversation.'
    : $('gExt').checked ? 'Related document not in the collection, and not linked to any filtered document.' : 'Related document not in the collection, which the graph currently hides.';
  else if (mode === 'graph' && $('gChat').checked && !chatCited.has(id)) why = 'Not cited in the current conversation.';
  else if (!view.some(r => r.id === id)) why = 'Excluded by the current filters.';
  else why = ADJ.has(id) ? 'Not drawn: its links are hidden by the graph options.' : 'Not drawn: it has no links.';
  const canFix = BYID.has(id);
  findMsg(esc(why) + (canFix ? ' <button id="findFix">Show it</button>' : ''), false);
  if (canFix) $('findFix').onclick = () => {
    if (mode === 'graph' && $('gChat').checked) { $('gChat').checked = false; buildGraph(); }
    if (!view.some(r => r.id === id)) $('reset').click();
    if (mode === 'graph' && !G.idx.has(id)) { $('gIso').checked = true; buildGraph(); }
    findDocument(id);
  };
}

/* ---------------- Chat ---------------- */
// The server stores each conversation; the browser only remembers the current session id.
let session = localStorage.getItem('chatSession'), chatRun = 0;  // chatRun: ignores replies to a session that was left
const CHAT_INTRO = '<div class="msg wait">Ask a question to start. Follow-up questions keep the context of the session.</div>';

// Render Markdown (headings, horizontal rules, ul/ol lists, bold, italic, inline code) and clickable document IDs.
function answerHtml(text) {
  const inline = s => esc(s)
    .replace(/`([^`]+)`/g, '<code>$1</code>')
    .replace(/\*\*(.+?)\*\*/g, '<b>$1</b>')
    .replace(/(^|[^*])\*([^*]+)\*(?!\*)/g, '$1<em>$2</em>')
    .replace(/\b\d{11}\b/g, id => BYID.has(id) ? `<a href="#" data-goto="${id}" title="${esc(titleOf(id))}">${id}</a>` : id);

  let html = '', listTag = null;
  const closeList = () => { if (listTag) { html += `</${listTag}>`; listTag = null; } };

  for (const line of text.split('\n')) {
    const trimmed = line.trim();
    if (!trimmed) { closeList(); continue; }
    if (/^(-{3,}|\*{3,}|_{3,})$/.test(trimmed)) { closeList(); html += '<hr>'; continue; }
    const heading = trimmed.match(/^(#{1,4})\s+(.*)$/);
    if (heading) {
      closeList();
      const lvl = heading[1].length;
      html += `<h${lvl}>${inline(heading[2])}</h${lvl}>`;
      continue;
    }
    const ulItem = line.match(/^\s*[-*•]\s+(.*)$/);
    if (ulItem) {
      if (listTag !== 'ul') { closeList(); html += '<ul>'; listTag = 'ul'; }
      html += `<li>${inline(ulItem[1])}</li>`;
      continue;
    }
    const olItem = line.match(/^\s*\d+\.\s+(.*)$/);
    if (olItem) {
      if (listTag !== 'ol') { closeList(); html += '<ol>'; listTag = 'ol'; }
      html += `<li>${inline(olItem[1])}</li>`;
      continue;
    }
    closeList();
    html += `<p>${inline(trimmed)}</p>`;
  }
  closeList();
  return html;
}
const sourcesHtml = s => s.length ? `<details><summary>${plural(s.length, 'abstract')} retrieved</summary><ul>${s.map(d => {
  const year = d.year ?? BYID.get(d.id)?.year ?? 'no date';
  const score = typeof d.score === 'number' ? ` · similarity ${d.score.toFixed(3)}` : '';
  return `<li><a href="#" data-goto="${esc(d.id)}">${esc(d.title)}</a> · ${esc(String(year))}${score}</li>`;
}).join('')}</ul></details>` : '';
function addMsg(cls, html) {
  const el = document.createElement('div'); el.className = 'msg ' + cls; el.innerHTML = html;
  $('msgs').append(el); el.scrollIntoView({block: cls === 'model' ? 'start' : 'end'}); return el;
}
function setSession(id) {
  session = id;
  if (id) localStorage.setItem('chatSession', id); else localStorage.removeItem('chatSession');
  if ($('deleteSession')) $('deleteSession').disabled = !id;
}
// The filters on the left also limit the abstracts the chat can retrieve.
function showChatScope() {
  const n = view.filter(r => r.abstract.trim()).length;
  $('chatScope').textContent = view.length === DATA.length ? `Searches all ${plural(n, 'abstract')}. Use the filters on the left to narrow the search.`
    : n ? `Searches the ${plural(n, 'abstract')} matching the filters on the left.` : 'No abstract matches the filters on the left.';
}
async function loadSessions() {
  let list = [];
  try { const res = await fetch('chat/sessions.json'); if (res.ok) list = await res.json(); } catch (e) { return; }
  $('sessions').innerHTML = `<option value="">${list.length ? 'Past sessions…' : 'No past sessions'}</option>` + list.map(s => {
    const title = s.title.length > 60 ? s.title.slice(0, 57) + '…' : s.title;
    return `<option value="${esc(s.id)}">${esc(new Date(s.updated.replace(' ', 'T') + 'Z').toLocaleDateString())} · ${esc(title)}</option>`; }).join('');
  $('sessions').disabled = !list.length;
  $('sessions').value = list.some(s => s.id === session) ? session : '';
}
// Show a saved session (or an empty one if id is null); the next question continues it.
async function openSession(id) {
  const run = ++chatRun;
  setSession(id); $('msgs').innerHTML = CHAT_INTRO; $('chatSend').disabled = false; $('sessions').value = id || '';
  chatCited.clear(); G.chatPos.clear();
  if (mode === 'graph' && $('gChat').checked) buildGraph();
  if (!session) return;
  try {
    const res = await fetch(`chat/${session}.json`), msgs = res.ok ? await res.json() : [];
    if (run !== chatRun || !msgs.length) return;
    $('msgs').innerHTML = '';
    for (const m of msgs) {
      m.role === 'user' ? addMsg('user', esc(m.content)) : addMsg('model', answerHtml(m.content) + sourcesHtml(m.sources));
      addCitedFromText(m.content);
    }
    if (mode === 'graph' && $('gChat').checked) buildGraph();
  } catch (e) { if (run === chatRun) addMsg('err', 'Could not load this session (is the server still running?).'); }
}
// Yield the events of a streamed reply (one JSON object per line).
async function* readEvents(res) {
  const reader = res.body.pipeThrough(new TextDecoderStream()).getReader();
  let buffer = '';
  for (;;) {
    const {value, done} = await reader.read();
    if (done) return;
    const lines = (buffer + value).split('\n');
    buffer = lines.pop();
    for (const line of lines) yield JSON.parse(line);
  }
}
// Text still being written: close a **bold** that is cut in the middle.
const partialHtml = text => answerHtml((text.split('\n').pop().match(/\*\*/g) || []).length % 2 ? text.replace(/\*\*$/, '') + (/\*\*$/.test(text) ? '' : '**') : text);

// Update the answer being written, and follow its end unless the user scrolled up.
function showReply(el, html) {
  const box = $('msgs'), follow = box.scrollHeight - box.scrollTop - box.clientHeight < 60;
  el.innerHTML = html;
  if (follow) box.scrollTop = box.scrollHeight;
}

async function sendChat() {
  const question = $('chatQ').value.trim();
  if (!question || $('chatSend').disabled) return;
  const run = ++chatRun, ids = view.length === DATA.length ? null : view.map(r => r.id);
  if (!$('msgs').querySelector('.user')) $('msgs').innerHTML = '';
  $('msgs').querySelectorAll('.err').forEach(el => el.remove());
  const asked = addMsg('user', esc(question)), wait = addMsg('wait', 'Thinking…');
  $('chatQ').value = ''; $('chatSend').disabled = true;
  let reply = null;
  try {
    const res = await fetch('chat', {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({session, question, ids, ...(FORCE_GEMINI !== null ? {forceGemini: FORCE_GEMINI} : {})})});
    if (!res.ok) throw new Error((await res.json()).error);
    let text = '', sources = [], saved = null;
    for await (const d of readEvents(res)) {
      if (d.error) throw new Error(d.error);
      if (d.session) saved = d.session;
      if (run !== chatRun) continue;  // the user left this session: let the answer finish, without showing it
      if (d.sources) {  // the answer starts here: drop any text written before the search
        sources = d.sources; text = ''; if (reply) { reply.remove(); reply = null; $('msgs').append(wait); }
        wait.textContent = `Writing an answer from ${plural(sources.length, 'abstract')}…`;
      }
      if (d.text) {
        text += d.text;
        if (!reply) { wait.remove(); reply = addMsg('model', ''); }
        showReply(reply, partialHtml(text));
      }
    }
    if (!saved) throw new Error('The connection was lost before the end of the answer.');
    loadSessions();
    if (run !== chatRun) return;
    setSession(saved);
    showReply(reply, answerHtml(text) + sourcesHtml(sources));
    const before = chatCited.size;
    addCitedFromText(question);
    addCitedFromText(text);
    if (mode === 'graph' && $('gChat').checked && chatCited.size !== before) buildGraph();
  } catch (e) {
    if (run !== chatRun) return;
    asked.remove(); wait.remove(); if (reply) reply.remove(); addMsg('err', esc(e.message));  // not saved: put the question back to retry
    if (!$('chatQ').value) $('chatQ').value = question;
  } finally { if (run === chatRun) $('chatSend').disabled = false; }
}
$('chatForm').addEventListener('submit', e => { e.preventDefault(); sendChat(); });
$('chatQ').addEventListener('keydown', e => { if (e.key === 'Enter' && !e.shiftKey && !e.isComposing) { e.preventDefault(); sendChat(); } });
$('newSession').onclick = () => { openSession(null); $('chatQ').value = ''; $('chatQ').focus(); };
$('deleteSession').onclick = async () => {
  if (!session) return;
  const id = session;
  $('deleteSession').disabled = true;
  try {
    const res = await fetch(`chat/${id}`, { method: 'DELETE' });
    if (!res.ok) {
      const msg = res.headers.get('content-type')?.includes('application/json') ? (await res.json()).error : '';
      throw new Error(msg || `HTTP ${res.status} ${res.statusText}`.trim());
    }
    await openSession(null);
    loadSessions();
  } catch (e) {
    addMsg('err', esc(e.message));
    $('deleteSession').disabled = !session;
  }
};
$('sessions').addEventListener('change', () => { openSession($('sessions').value || null); $('chatQ').focus(); });
$('msgs').addEventListener('click', e => { const a = e.target.closest('[data-goto]'); if (a) { e.preventDefault(); showDetail(a.dataset.goto); centerOn(a.dataset.goto); } });

/* ---------------- GraphRAG Chat (ADK Agents + Dynamic Spanner Graph) ---------------- */
const GRAPHRAG_INTRO = '<div class="msg wait">Ask a space medicine question — the ADK multi-agent pipeline will search Spanner Graph (Documents + Atomic Facts) and synthesize a grounded answer.</div>';
let grSession = localStorage.getItem('graphragSession') || null, grChatRun = 0;
let grChatShare = +localStorage.getItem('grChatShare') || CHAT_SHARE;
const setGrSession = id => {
  grSession = id;
  id ? localStorage.setItem('graphragSession', id) : localStorage.removeItem('graphragSession');
  if ($('grDeleteSession')) $('grDeleteSession').disabled = !id;
};

function setGrChatShare(share) {
  const h = $('graphragWrap').clientHeight; if (!h) return;
  const px = Math.max(Math.min(CHAT_MIN, h / 2), Math.min(h - $('grDivider').offsetHeight - GRAPH_MIN, share * h));
  $('grChat').style.height = px + 'px';
  $('grDivider').setAttribute('aria-valuenow', Math.round(px / h * 100));
  if (!GRG.userView) grFit();
  grDraw();
}
(() => {
  let drag = null;
  $('grDivider').addEventListener('pointerdown', e => {
    e.preventDefault(); $('grDivider').setPointerCapture(e.pointerId); drag = e.pointerId; document.body.style.userSelect = 'none';
  });
  $('grDivider').addEventListener('pointermove', e => {
    if (e.pointerId !== drag) return;
    const rect = $('graphragWrap').getBoundingClientRect();
    if (rect.height) { grChatShare = Math.max(0.15, Math.min(0.85, (rect.bottom - e.clientY) / rect.height)); setGrChatShare(grChatShare); }
  });
  const end = e => { if (e.pointerId !== drag) return; drag = null; document.body.style.userSelect = ''; localStorage.setItem('grChatShare', grChatShare.toFixed(3)); };
  $('grDivider').addEventListener('pointerup', end); $('grDivider').addEventListener('pointercancel', end);
  $('grDivider').addEventListener('dblclick', () => { grChatShare = CHAT_SHARE; setGrChatShare(grChatShare); localStorage.removeItem('grChatShare'); });
})();

const GRG = { nodes: [], nodeMap: new Map(), edges: [], edgeSet: new Set(), tx: 0, ty: 0, scale: 1, hover: -1, drag: -1, pan: null, anim: 0, userView: false };
const grCanvas = $('grCanvas'), grCtx = grCanvas.getContext('2d');
const grScreenToWorld = (x, y) => [(x - GRG.tx) / GRG.scale, (y - GRG.ty) / GRG.scale];

function grLegend() {
  $('grLegend').innerHTML =
    `<span><i style="background:#1d4ed8"></i>Document (click for details)</span>` +
    `<span><i style="background:#059669"></i>Atomic Fact (vector search)</span>` +
    `<span><i style="background:#d97706"></i>Atomic Fact (graph hop)</span>`;
  $('grLegend').style.display = 'flex';
}
grLegend();

function grReset() {
  cancelAnimationFrame(GRG.anim); GRG.anim = 0;
  GRG.nodes = []; GRG.nodeMap.clear(); GRG.edges = []; GRG.edgeSet.clear();
  GRG.hover = -1; GRG.drag = -1; GRG.userView = false;
  $('grEmpty').style.display = 'flex';
  $('grStats').textContent = '';
  grDraw();
}

function grEnsureNode(key, data) {
  if (GRG.nodeMap.has(key)) return GRG.nodeMap.get(key);
  const idx = GRG.nodes.length;
  const angle = idx * 2.39996;
  const r = 45 + Math.sqrt(idx + 1) * 32;
  const node = { key, x: Math.cos(angle) * r, y: Math.sin(angle) * r, vx: 0, vy: 0, ...data };
  GRG.nodes.push(node);
  GRG.nodeMap.set(key, idx);
  return idx;
}

function grAddElements(elements) {
  if (!elements || !elements.length) return;
  let added = false;
  for (const g of elements) {
    const doc = g.document || {}, fact = g.atomic_fact || {}, method = g.retrieval_method || 'vector_search';
    if (!doc.id || !fact.id) continue;
    const dKey = 'doc:' + doc.id;
    const dIdx = grEnsureNode(dKey, {
      kind: 'document',
      id: doc.id,
      title: doc.title || doc.id,
      text: doc.text || '',
      r: 12,
      color: '#1d4ed8',
      method,
    });
    const fKey = 'fact:' + fact.id;
    const isNewFact = !GRG.nodeMap.has(fKey);
    const fIdx = grEnsureNode(fKey, {
      kind: 'atomic_fact',
      id: fact.id,
      docId: doc.id,
      title: fact.text || fact.id,
      text: fact.text || '',
      r: 6.5,
      color: method === 'graph_hop' ? '#d97706' : '#059669',
      method,
    });
    if (isNewFact) {
      const parent = GRG.nodes[dIdx];
      const ang = Math.random() * Math.PI * 2;
      GRG.nodes[fIdx].x = parent.x + Math.cos(ang) * 42;
      GRG.nodes[fIdx].y = parent.y + Math.sin(ang) * 42;
    }
    const eKey = `${dIdx}->${fIdx}`;
    if (!GRG.edgeSet.has(eKey)) {
      GRG.edgeSet.add(eKey);
      GRG.edges.push([dIdx, fIdx, method]);
      added = true;
    }
  }
  if (added) {
    $('grEmpty').style.display = 'none';
    const docCount = GRG.nodes.filter(n => n.kind === 'document').length;
    const factCount = GRG.nodes.filter(n => n.kind === 'atomic_fact').length;
    $('grStats').textContent = `${docCount} documents · ${factCount} atomic facts · ${GRG.edges.length} links`;
    grRunLayout(140);
  }
}

function grAddSources(sources) {
  if (!sources || !sources.length) return;
  const reconstructed = [];
  let addedDocOnly = false;
  for (const s of sources) {
    if (!s.id) continue;
    if (Array.isArray(s.facts) && s.facts.length) {
      for (const f of s.facts) {
        reconstructed.push({
          retrieval_method: f.method || 'vector_search',
          document: { id: s.id, title: s.title || s.id, text: '' },
          atomic_fact: { id: f.id, text: f.text || '' },
        });
      }
    } else if (!GRG.nodeMap.has('doc:' + s.id)) {
      grEnsureNode('doc:' + s.id, { kind: 'document', id: s.id, title: s.title || s.id, text: '', r: 12, color: '#1d4ed8', method: 'vector_search' });
      addedDocOnly = true;
    }
  }
  if (reconstructed.length) grAddElements(reconstructed);
  else if (addedDocOnly) {
    $('grEmpty').style.display = 'none';
    $('grStats').textContent = `${GRG.nodes.length} documents`;
    grRunLayout(80);
  }
}

function grRunLayout(ticks = 140) {
  cancelAnimationFrame(GRG.anim);
  let left = ticks;
  function step() {
    const N = GRG.nodes, n = N.length;
    if (!n) { GRG.anim = 0; return; }
    for (let i = 0; i < n; i++) {
      const a = N[i];
      a.vx -= a.x * 0.004; a.vy -= a.y * 0.004;
      for (let j = i + 1; j < n; j++) {
        const b = N[j], dx = b.x - a.x, dy = b.y - a.y, d2 = dx * dx + dy * dy + 1;
        if (d2 > 90000) continue;
        const f = 520 / d2, d = Math.sqrt(d2);
        a.vx -= f * dx / d; a.vy -= f * dy / d;
        b.vx += f * dx / d; b.vy += f * dy / d;
      }
    }
    for (const [i, j] of GRG.edges) {
      const a = N[i], b = N[j], dx = b.x - a.x, dy = b.y - a.y, d = Math.sqrt(dx * dx + dy * dy) || 1;
      const f = (d - 55) * 0.05;
      a.vx += f * dx / d; a.vy += f * dy / d;
      b.vx -= f * dx / d; b.vy -= f * dy / d;
    }
    for (let i = 0; i < n; i++) {
      if (i === GRG.drag) continue;
      N[i].vx *= 0.8; N[i].vy *= 0.8;
      N[i].x += N[i].vx; N[i].y += N[i].vy;
    }
    if (!GRG.userView) grFit();
    grDraw();
    if (--left > 0) GRG.anim = requestAnimationFrame(step);
    else GRG.anim = 0;
  }
  GRG.anim = requestAnimationFrame(step);
}

function grFit() {
  const N = GRG.nodes, w = grCanvas.clientWidth, h = grCanvas.clientHeight;
  if (!w || !h || !N.length) return;
  let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity;
  for (const n of N) { x0 = Math.min(x0, n.x - 20); x1 = Math.max(x1, n.x + 20); y0 = Math.min(y0, n.y - 20); y1 = Math.max(y1, n.y + 20); }
  const s = Math.min(2.2, Math.max(0.2, 0.82 * Math.min(w / Math.max(1, x1 - x0), h / Math.max(1, y1 - y0))));
  GRG.scale = s; GRG.tx = w / 2 - (x0 + x1) / 2 * s; GRG.ty = h / 2 - (y0 + y1) / 2 * s;
}

function grDraw() {
  const dpr = devicePixelRatio || 1, w = grCanvas.clientWidth, h = grCanvas.clientHeight;
  if (!w || !h) return;
  if (grCanvas.width !== w * dpr || grCanvas.height !== h * dpr) { grCanvas.width = w * dpr; grCanvas.height = h * dpr; }
  grCtx.setTransform(dpr, 0, 0, dpr, 0, 0);
  grCtx.clearRect(0, 0, w, h);
  if (!GRG.nodes.length) return;
  grCtx.save(); grCtx.translate(GRG.tx, GRG.ty); grCtx.scale(GRG.scale, GRG.scale);
  for (const [i, j, method] of GRG.edges) {
    const a = GRG.nodes[i], b = GRG.nodes[j];
    const hi = i === GRG.hover || j === GRG.hover;
    grCtx.strokeStyle = hi ? '#0f172a' : (method === 'graph_hop' ? 'rgba(217,119,6,0.45)' : 'rgba(5,150,105,0.4)');
    grCtx.lineWidth = (hi ? 2 : 1.1) / GRG.scale;
    grCtx.beginPath(); grCtx.moveTo(a.x, a.y); grCtx.lineTo(b.x, b.y); grCtx.stroke();
  }
  for (let i = 0; i < GRG.nodes.length; i++) {
    const n = GRG.nodes[i];
    grCtx.beginPath(); grCtx.arc(n.x, n.y, n.r, 0, Math.PI * 2);
    grCtx.fillStyle = n.color; grCtx.fill();
    grCtx.strokeStyle = i === GRG.hover ? '#0f172a' : '#fff';
    grCtx.lineWidth = (i === GRG.hover ? 2.5 : 1.4) / GRG.scale;
    grCtx.stroke();
    if (n.kind === 'document' && (GRG.scale > 0.45 || i === GRG.hover)) {
      grCtx.font = `600 ${Math.max(10, 11 / Math.sqrt(GRG.scale))}px system-ui, sans-serif`;
      grCtx.fillStyle = '#0f172a';
      const label = n.title.length > 34 ? n.title.slice(0, 31) + '…' : n.title;
      grCtx.fillText(label, n.x + n.r + 5, n.y + 4);
    }
  }
  grCtx.restore();
}

function grHit(x, y) {
  const [wx, wy] = grScreenToWorld(x, y);
  for (let i = GRG.nodes.length - 1; i >= 0; i--) {
    const n = GRG.nodes[i], dx = n.x - wx, dy = n.y - wy, hr = n.r + 5 / GRG.scale;
    if (dx * dx + dy * dy <= hr * hr) return i;
  }
  return -1;
}

grCanvas.addEventListener('pointerdown', e => {
  const rect = grCanvas.getBoundingClientRect(), x = e.clientX - rect.left, y = e.clientY - rect.top;
  const hit = grHit(x, y);
  GRG.pan = { x: e.clientX, y: e.clientY, tx: GRG.tx, ty: GRG.ty, moved: false };
  GRG.drag = hit;
  grCanvas.setPointerCapture(e.pointerId);
});
grCanvas.addEventListener('pointermove', e => {
  const rect = grCanvas.getBoundingClientRect(), x = e.clientX - rect.left, y = e.clientY - rect.top;
  if (GRG.pan) {
    const dx = e.clientX - GRG.pan.x, dy = e.clientY - GRG.pan.y;
    if (Math.hypot(dx, dy) > 4) GRG.pan.moved = true;
    if (GRG.drag >= 0) {
      const [wx, wy] = grScreenToWorld(x, y);
      GRG.nodes[GRG.drag].x = wx; GRG.nodes[GRG.drag].y = wy;
    } else {
      GRG.userView = true; GRG.tx = GRG.pan.tx + dx; GRG.ty = GRG.pan.ty + dy;
    }
    grDraw(); return;
  }
  const h = grHit(x, y);
  if (h !== GRG.hover) { GRG.hover = h; grDraw(); }
  grCanvas.style.cursor = (h >= 0 && GRG.nodes[h].kind === 'document') ? 'pointer' : 'grab';
  if (h >= 0) {
    const n = GRG.nodes[h];
    $('grTip').style.display = 'block';
    $('grTip').style.left = Math.min(rect.width - 260, x + 14) + 'px';
    $('grTip').style.top = Math.min(rect.height - 80, y + 14) + 'px';
    $('grTip').innerHTML = n.kind === 'document'
      ? `<b>${esc(n.title)}</b><br><span style="color:var(--muted)">Document ${esc(n.id)} · Click to open</span>`
      : `<b>Atomic Fact (${esc(n.method)})</b><br>${esc(n.text.slice(0, 180))}${n.text.length > 180 ? '…' : ''}`;
  } else {
    $('grTip').style.display = 'none';
  }
});
grCanvas.addEventListener('pointerup', e => {
  const moved = GRG.pan && GRG.pan.moved, hit = GRG.drag;
  GRG.pan = null; GRG.drag = -1;
  if (!moved && hit >= 0) {
    const n = GRG.nodes[hit];
    if (n.kind === 'document') showDetail(n.id);
  }
});
grCanvas.addEventListener('wheel', e => {
  e.preventDefault();
  const rect = grCanvas.getBoundingClientRect(), x = e.clientX - rect.left, y = e.clientY - rect.top;
  const k = e.deltaY < 0 ? 1.14 : 1 / 1.14, ns = Math.max(0.15, Math.min(4, GRG.scale * k));
  GRG.userView = true;
  GRG.tx = x - (x - GRG.tx) * (ns / GRG.scale);
  GRG.ty = y - (y - GRG.ty) * (ns / GRG.scale);
  GRG.scale = ns;
  grDraw();
}, { passive: false });
new ResizeObserver(() => grDraw()).observe($('grGraphWrap'));
$('grFit').onclick = () => { GRG.userView = false; grFit(); grDraw(); };
$('grRelayout').onclick = () => { GRG.userView = false; grRunLayout(140); };

function addGrMsg(cls, html) {
  const el = document.createElement('div'); el.className = 'msg ' + cls; el.innerHTML = html;
  const box = $('grMsgs'); box.append(el); box.scrollTop = box.scrollHeight; return el;
}
function showGrReply(el, html) {
  const box = $('grMsgs'), follow = box.scrollHeight - box.scrollTop - box.clientHeight < 60;
  el.innerHTML = html;
  if (follow) box.scrollTop = box.scrollHeight;
}
async function loadGrSessions() {
  let list = [];
  try { const res = await fetch('graphrag-chat/sessions.json'); if (res.ok) list = await res.json(); } catch (e) { return; }
  $('grSessions').innerHTML = `<option value="">${list.length ? 'Past sessions…' : 'No past sessions'}</option>` + list.map(s => {
    const title = s.title.length > 60 ? s.title.slice(0, 57) + '…' : s.title;
    return `<option value="${esc(s.id)}">${esc(new Date(s.updated.replace(' ', 'T') + 'Z').toLocaleDateString())} · ${esc(title)}</option>`;
  }).join('');
  $('grSessions').disabled = !list.length;
  $('grSessions').value = list.some(s => s.id === grSession) ? grSession : '';
}
function renderGrFaqs(faqs) {
  const box = $('grFaqs'), list = $('grFaqsList');
  if (!faqs || !faqs.length) {
    box.style.display = 'none';
    list.innerHTML = '';
    return;
  }
  $('grFaqsTitle').textContent = `Related FAQs (${faqs.length})`;
  list.innerHTML = faqs.map(f => {
    const docLink = f.document_id
      ? `<a href="#" data-goto="${esc(f.document_id)}">${esc(f.document_id)}</a>`
      : '';
    return `<div class="gr-faq-item"><div class="gr-faq-q">${esc(f.question || '')}</div><div class="gr-faq-a">${esc(f.answer || '')}</div>${docLink ? `<div class="gr-faq-meta">${docLink}</div>` : ''}</div>`;
  }).join('');
  box.style.display = 'block';
}

async function openGrSession(id) {
  const run = ++grChatRun;
  setGrSession(id); $('grMsgs').innerHTML = GRAPHRAG_INTRO; $('grSend').disabled = false; $('grSessions').value = id || '';
  grReset();
  renderGrFaqs([]);
  if (!grSession) return;
  try {
    const res = await fetch(`graphrag-chat/${grSession}.json`), msgs = res.ok ? await res.json() : [];
    if (run !== grChatRun || !msgs.length) return;
    $('grMsgs').innerHTML = '';
    for (const m of msgs) {
      if (m.role === 'user') addGrMsg('user', esc(m.content));
      else { addGrMsg('model', answerHtml(m.content) + sourcesHtml(m.sources)); grAddSources(m.sources); }
    }
  } catch (e) { if (run === grChatRun) addGrMsg('err', 'Could not load this session (is the server still running?).'); }
}
async function sendGrChat() {
  const question = $('grQ').value.trim();
  if (!question || $('grSend').disabled) return;
  const run = ++grChatRun;
  if (!$('grMsgs').querySelector('.user')) $('grMsgs').innerHTML = '';
  $('grMsgs').querySelectorAll('.err').forEach(el => el.remove());
  const asked = addGrMsg('user', esc(question)), wait = addGrMsg('wait', 'Routing query…');
  $('grQ').value = ''; $('grSend').disabled = true;
  renderGrFaqs([]);
  let reply = null;
  try {
    const res = await fetch('graphrag-chat', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({session: grSession, question, ...(FORCE_GEMINI !== null ? {forceGemini: FORCE_GEMINI} : {})}),
    });
    if (!res.ok) throw new Error((await res.json()).error);
    let text = '', sources = [], latestFaqs = [], saved = null, traceId = null;
    for await (const d of readEvents(res)) {
      if (d.error) throw new Error(d.error);
      if (d.session) saved = d.session;
      if (d.trace) traceId = d.trace;
      if (run !== grChatRun) continue;
      if (d.status && !reply) wait.textContent = d.status;
      if (d.elements) grAddElements(d.elements);
      if (d.sources) sources = d.sources;
      if (d.faqs) { latestFaqs = d.faqs; if (sources.length) renderGrFaqs(latestFaqs); }
      if (d.text) {
        text += d.text;
        if (!reply) { wait.remove(); reply = addGrMsg('model', ''); }
        showGrReply(reply, partialHtml(text));
      }
    }
    if (!saved) throw new Error('The connection was lost before the end of the answer.');
    loadGrSessions();
    if (run !== grChatRun) return;
    setGrSession(saved);
    if (!reply) { wait.remove(); reply = addGrMsg('model', ''); }
    const traceLink = traceId ? `<a href="#" class="trace-link" data-trace="${esc(traceId)}">Trace ${esc(traceId.slice(0, 8))}…</a>` : '';
    showGrReply(reply, answerHtml(text) + sourcesHtml(sources) + traceLink);
    renderGrFaqs(sources.length ? latestFaqs : []);
  } catch (e) {
    if (run !== grChatRun) return;
    asked.remove(); wait.remove(); if (reply) reply.remove(); addGrMsg('err', esc(e.message));
    if (!$('grQ').value) $('grQ').value = question;
  } finally { if (run === grChatRun) $('grSend').disabled = false; }
}
$('grForm').addEventListener('submit', e => { e.preventDefault(); sendGrChat(); });
$('grQ').addEventListener('keydown', e => { if (e.key === 'Enter' && !e.shiftKey && !e.isComposing) { e.preventDefault(); sendGrChat(); } });
$('grNewSession').onclick = () => { openGrSession(null); $('grQ').value = ''; $('grQ').focus(); };
$('grDeleteSession').onclick = async () => {
  if (!grSession) return;
  const id = grSession;
  $('grDeleteSession').disabled = true;
  try {
    const res = await fetch(`graphrag-chat/${id}`, { method: 'DELETE' });
    if (!res.ok) {
      const msg = res.headers.get('content-type')?.includes('application/json') ? (await res.json()).error : '';
      throw new Error(msg || `HTTP ${res.status} ${res.statusText}`.trim());
    }
    await openGrSession(null);
    loadGrSessions();
  } catch (e) {
    addGrMsg('err', esc(e.message));
    $('grDeleteSession').disabled = !grSession;
  }
};
$('grSessions').addEventListener('change', () => { openGrSession($('grSessions').value || null); $('grQ').focus(); });
$('grMsgs').addEventListener('click', e => {
  const tr = e.target.closest('[data-trace]');
  if (tr) { e.preventDefault(); setMode('telemetry'); loadTraceDetail(tr.dataset.trace); return; }
  const a = e.target.closest('[data-goto]');
  if (a) { e.preventDefault(); showDetail(a.dataset.goto); }
});
$('grFaqsList').addEventListener('click', e => { const a = e.target.closest('[data-goto]'); if (a) { e.preventDefault(); showDetail(a.dataset.goto); } });

/* ---------------- Settings (.env) ---------------- */
let SETTINGS = [], FORCE_GEMINI = null;
(async () => {
  try {
    const res = await fetch('settings.json');
    if (res.ok) {
      const items = await res.json();
      const fg = items.find(p => p.name === 'FORCE_GEMINI');
      if (fg) FORCE_GEMINI = fg.value === 'true';
    }
  } catch (e) { /* settings optional */ }
})();
$('settings').onclick = async () => {
  $('setMsg').textContent = ''; $('setFields').innerHTML = ''; $('setSave').disabled = true; $('setDlg').showModal();
  try {
    const res = await fetch('settings.json'), d = await res.json();
    if (!res.ok) throw new Error(d.error);
    SETTINGS = d; $('setSave').disabled = false;
    const fgItem = d.find(p => p.name === 'FORCE_GEMINI');
    if (fgItem) FORCE_GEMINI = fgItem.value === 'true';
    const hints = {
      LOCAL_MODEL_URL: 'Optional OpenAI-compatible local endpoint (e.g. http://localhost:11434/v1). Leave empty to use Gemini on Vertex AI.',
      LOCAL_MODEL_API_KEY: 'Optional API key if the local endpoint requires authentication.',
      LOCAL_MODEL_NAME: 'Model served by the local endpoint (fetched automatically from the endpoint URL).',
      FORCE_GEMINI: 'Use Gemini instead of the local model when both a Gemini API key/project and a local model server are configured.',
    };
    const idxByName = Object.fromEntries(d.map((p, i) => [p.name, i]));
    const updateForceGeminiState = () => {
      const fgIdx = idxByName.FORCE_GEMINI;
      if (fgIdx === undefined) return;
      const cb = $('set' + fgIdx);
      const urlIdx = idxByName.LOCAL_MODEL_URL;
      const hasLocal = urlIdx !== undefined && Boolean($('set' + urlIdx).value.trim());
      const geminiKeys = ['GEMINI_API_KEY', 'GOOGLE_API_KEY', 'API_KEY', 'GOOGLE_CLOUD_PROJECT'];
      const hasGemini = geminiKeys.some(k => {
        const idx = idxByName[k];
        if (idx === undefined) return false;
        const p = SETTINGS[idx], val = $('set' + idx).value.trim();
        if (p.secret) return Boolean(val) || p.isSet;
        return Boolean(val) && val !== 'your-gcp-project-id';
      });
      cb.disabled = !(hasLocal && hasGemini);
    };
    const fetchLocalModels = async () => {
      const nameIdx = idxByName.LOCAL_MODEL_NAME, urlIdx = idxByName.LOCAL_MODEL_URL;
      if (nameIdx === undefined || urlIdx === undefined) return;
      const sel = $('set' + nameIdx), url = $('set' + urlIdx).value.trim();
      const apiKey = idxByName.LOCAL_MODEL_API_KEY !== undefined ? $('set' + idxByName.LOCAL_MODEL_API_KEY).value.trim() : '';
      const current = sel.value || SETTINGS[nameIdx].value;
      updateForceGeminiState();
      if (!url) { sel.innerHTML = '<option value="">(using Gemini on Vertex AI)</option>'; sel.disabled = true; return; }
      sel.disabled = true; sel.innerHTML = '<option value="">Loading models…</option>'; $('setMsg').textContent = '';
      try {
        const res = await fetch('local-models', {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({url, apiKey})});
        const payload = await res.json();
        if (!res.ok) throw new Error(payload.error);
        const models = payload.models || [];
        if (!models.length) { sel.innerHTML = '<option value="">No models returned by endpoint</option>'; return; }
        sel.innerHTML = models.map(m => `<option value="${esc(m)}">${esc(m)}</option>`).join('');
        sel.value = models.includes(current) ? current : models[0];
        sel.disabled = false;
      } catch (err) {
        sel.innerHTML = current ? `<option value="${esc(current)}">${esc(current)}</option>` : '<option value="">Unavailable</option>';
        $('setMsg').textContent = err.message;
      }
    };
    $('setFields').innerHTML = d.map((p, i) => {
      const hint = p.max ? `Abstracts retrieved for each chat question (${p.min} to ${p.max}).` : (hints[p.name] || '');
      if (p.type === 'bool' || p.name === 'FORCE_GEMINI') {
        const checked = p.value === 'true' ? 'checked' : '';
        return `<label class="set-check" for="set${i}"><input id="set${i}" type="checkbox" ${checked}> Force Gemini model</label>${hint ? `<p class="hint">${hint}</p>` : ''}`;
      }
      let input;
      if (p.secret) {
        input = `<input id="set${i}" type="password" autocomplete="new-password" placeholder="${p.isSet ? '•••••••• (leave empty to keep)' : 'not set'}">`;
      } else if (p.name === 'LOCAL_MODEL_URL') {
        input = `<input id="set${i}" type="url" placeholder="http://localhost:11434/v1" value="${esc(p.value)}">`;
      } else if (p.name === 'LOCAL_MODEL_NAME') {
        const opt = p.value ? `<option value="${esc(p.value)}">${esc(p.value)}</option>` : '<option value="">(enter endpoint URL first)</option>';
        input = `<div class="row2"><select id="set${i}">${opt}</select><button type="button" id="refreshModels" style="flex:none">Refresh</button></div>`;
      } else {
        input = `<input id="set${i}" type="${p.max ? 'number' : 'text'}" ${p.max ? `min="${p.min}" max="${p.max}" step="1" required` : ''} value="${esc(p.value)}">`;
      }
      return `<label for="set${i}">${esc(p.name)}</label>${input}${hint ? `<p class="hint">${hint}</p>` : ''}`;
    }).join('');
    if (idxByName.LOCAL_MODEL_NAME !== undefined) {
      $('refreshModels').onclick = fetchLocalModels;
      if (idxByName.LOCAL_MODEL_URL !== undefined) $('set' + idxByName.LOCAL_MODEL_URL).addEventListener('change', fetchLocalModels);
      if (idxByName.LOCAL_MODEL_API_KEY !== undefined) $('set' + idxByName.LOCAL_MODEL_API_KEY).addEventListener('change', fetchLocalModels);
      fetchLocalModels();
    }
    ['GEMINI_API_KEY', 'GOOGLE_API_KEY', 'API_KEY', 'GOOGLE_CLOUD_PROJECT', 'LOCAL_MODEL_URL'].forEach(k => {
      if (idxByName[k] !== undefined) $('set' + idxByName[k]).addEventListener('input', updateForceGeminiState);
    });
    updateForceGeminiState();
  } catch (e) { $('setMsg').textContent = e.message; }
};
$('setCancel').onclick = () => $('setDlg').close();
$('setForm').addEventListener('submit', async e => {
  e.preventDefault();
  const changes = {};
  SETTINGS.forEach((p, i) => {
    const el = $('set' + i);
    const v = (p.type === 'bool' || p.name === 'FORCE_GEMINI') ? (el.checked ? 'true' : 'false') : el.value;
    if (v !== p.value) changes[p.name] = v;
  });
  try {
    if (Object.keys(changes).length) {
      const res = await fetch('settings', {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(changes)});
      if (!res.ok) throw new Error((await res.json()).error);
      if ('FORCE_GEMINI' in changes) FORCE_GEMINI = changes.FORCE_GEMINI === 'true';
    }
    $('setDlg').close();
  } catch (err) { $('setMsg').textContent = err.message; }
});

$('findForm').addEventListener('submit', e => { e.preventDefault(); findDocument($('findId').value.trim()); });
document.querySelectorAll('th').forEach(th => th.onclick = () => {
  sort = {k: th.dataset.k, dir: sort.k === th.dataset.k ? -sort.dir : 1}; doSort(); render(); });
$('tb').addEventListener('click', e => { const tr = e.target.closest('tr'); if (tr) showDetail(tr.dataset.id); });

/* ---------------- Telemetry dashboard ---------------- */
const fmtMs = v => v == null ? '—' : (v >= 1000 ? `${(v / 1000).toFixed(2)} s` : `${Math.round(v)} ms`);
const fmtTime = ns => ns ? new Date(ns / 1e6).toLocaleTimeString() : '—';
const fmtNum = v => v == null ? '0' : Number(v).toLocaleString();

async function loadTelemetry() {
  const win = $('telWindow').value, status = $('telStatus').value;
  $('telMsg').textContent = 'Loading…';
  try {
    const runsUrl = `api/telemetry/runs?limit=50${status ? `&status=${encodeURIComponent(status)}` : ''}`;
    const [mRes, rRes] = await Promise.all([
      fetch(`api/telemetry/metrics?window=${encodeURIComponent(win)}`),
      fetch(runsUrl),
    ]);
    if (!mRes.ok) throw new Error((await mRes.json()).error || `HTTP ${mRes.status}`);
    if (!rRes.ok) throw new Error((await rRes.json()).error || `HTTP ${rRes.status}`);
    const metrics = await mRes.json(), runs = (await rRes.json()).runs || [];
    renderTelKpis(metrics.kpis || {});
    renderTelAgents(metrics.agents || []);
    renderTelTools(metrics.tools || []);
    renderTelRuns(runs);
    await loadTelemetryLogs();
    $('telMsg').textContent = `Updated ${new Date().toLocaleTimeString()}`;
  } catch (err) {
    $('telMsg').textContent = err.message;
  }
}

function renderTelKpis(k) {
  const tok = k.tokens || {};
  const cards = [
    ['Runs', fmtNum(k.runs), `${fmtNum(k.errors)} errors (${((k.error_rate || 0) * 100).toFixed(1)}%)`],
    ['E2E Latency p50', fmtMs(k.e2e_ms?.p50), `p95 ${fmtMs(k.e2e_ms?.p95)}`],
    ['Answer TTFT p50', fmtMs(k.answer_ttft_ms?.p50), `p95 ${fmtMs(k.answer_ttft_ms?.p95)}`],
    ['LLM TTFT p50', fmtMs(k.llm_ttft_ms?.p50), `${fmtNum(k.llm_calls)} LLM · ${fmtNum(k.tool_calls)} tools`],
    ['Tokens (In / Out)', `${fmtNum(tok.input_tokens)} / ${fmtNum(tok.output_tokens)}`, `Think ${fmtNum(tok.reasoning_tokens)} · Cached ${fmtNum(tok.cached_tokens)}`],
  ];
  $('telKpis').innerHTML = cards.map(([label, val, sub]) =>
    `<div class="tel-kpi"><div class="tel-kpi-label">${esc(label)}</div><div class="tel-kpi-val">${esc(val)}</div><div class="tel-kpi-sub">${esc(sub)}</div></div>`
  ).join('');
}

function renderTelRuns(runs) {
  if (!runs.length) { $('telRuns').innerHTML = '<tr><td colspan="7" style="color:var(--muted)">No runs recorded yet.</td></tr>'; return; }
  $('telRuns').innerHTML = runs.map(r => {
    const cls = r.status === 'ERROR' ? 'err' : 'ok';
    const tok = (r.input_tokens || 0) + (r.output_tokens || 0) + (r.reasoning_tokens || 0);
    return `<tr class="tel-click" data-trace="${esc(r.trace_id)}">` +
      `<td>${esc(fmtTime(r.start_ns))}</td>` +
      `<td><span class="tel-badge ${cls}">${esc(r.status)}</span></td>` +
      `<td>${esc(fmtMs(r.duration_ms))}</td>` +
      `<td>${esc(fmtMs(r.answer_ttft_ms))}</td>` +
      `<td>${esc(fmtNum(tok))}</td>` +
      `<td>${esc(r.model || '—')}</td>` +
      `<td>${esc(r.query || '—')}</td></tr>`;
  }).join('');
}

function renderTelAgents(agents) {
  if (!agents.length) { $('telAgents').innerHTML = '<tr><td colspan="7" style="color:var(--muted)">No agent spans.</td></tr>'; return; }
  $('telAgents').innerHTML = agents.map(a => {
    const t = a.tokens || {};
    return `<tr><td><b>${esc(a.agent)}</b></td><td>${a.invocations}</td>` +
      `<td>${esc(fmtMs(a.latency_ms?.avg))} / ${esc(fmtMs(a.latency_ms?.p95))}</td>` +
      `<td>${a.llm_calls}</td><td>${esc(fmtMs(a.ttft_ms?.p50))}</td><td>${a.tool_calls}</td>` +
      `<td>${fmtNum(t.input_tokens)} / ${fmtNum(t.output_tokens)} / ${fmtNum(t.reasoning_tokens)}</td></tr>`;
  }).join('');
}

function renderTelTools(tools) {
  if (!tools.length) { $('telTools').innerHTML = '<tr><td colspan="5" style="color:var(--muted)">No tool spans.</td></tr>'; return; }
  $('telTools').innerHTML = tools.map(t =>
    `<tr><td><b>${esc(t.tool)}</b></td><td>${t.calls}</td><td>${t.errors}</td>` +
    `<td>${esc(fmtMs(t.latency_ms?.avg))} / ${esc(fmtMs(t.latency_ms?.p95))}</td>` +
    `<td>${esc((t.agents || []).join(', ') || '—')}</td></tr>`
  ).join('');
}

async function loadTelemetryLogs() {
  const level = $('telLogLevel').value, q = $('telLogQ').value.trim(), win = $('telWindow').value;
  const params = new URLSearchParams({ limit: '100', window: win });
  if (level) params.set('level', level);
  if (q) params.set('q', q);
  try {
    const res = await fetch(`api/telemetry/logs?${params}`);
    if (!res.ok) return;
    const logs = (await res.json()).logs || [];
    if (!logs.length) { $('telLogs').innerHTML = '<tr><td colspan="5" style="color:var(--muted)">No matching logs.</td></tr>'; return; }
    $('telLogs').innerHTML = logs.map(l => {
      const cls = l.level === 'ERROR' || l.level === 'CRITICAL' ? 'err' : 'kind';
      const traceCell = l.trace_id ? `<a href="#" data-trace="${esc(l.trace_id)}">${esc(l.trace_id.slice(0, 8))}…</a>` : '—';
      return `<tr><td>${esc(fmtTime(l.ts_ns))}</td><td><span class="tel-badge ${cls}">${esc(l.level)}</span></td>` +
        `<td>${esc(l.logger)}</td><td>${traceCell}</td><td style="white-space:pre-wrap">${esc(l.message)}</td></tr>`;
    }).join('');
  } catch (e) { /* ignore transient log fetch errors */ }
}

let activeTraceData = null;
const collapsedSpans = new Set();
const openSpanDetails = new Set();

function buildSpanTree(spans) {
  const byId = new Map(spans.map(s => [s.span_id, { ...s, children: [] }]));
  const roots = [];
  for (const node of byId.values()) {
    const parent = node.parent_span_id ? byId.get(node.parent_span_id) : null;
    if (parent && parent !== node) parent.children.push(node);
    else roots.push(node);
  }
  const sortRec = list => {
    list.sort((a, b) => a.start_ns - b.start_ns);
    for (const n of list) sortRec(n.children);
  };
  sortRec(roots);
  return roots;
}

function renderTraceWaterfall() {
  if (!activeTraceData) return;
  const spans = activeTraceData.spans || [];
  if (!spans.length) { $('telTraceSpans').innerHTML = '<div style="padding:10px;color:var(--muted)">No spans recorded.</div>'; return; }

  const minStart = Math.min(...spans.map(s => s.start_ns));
  const maxEnd = Math.max(...spans.map(s => s.end_ns), minStart + 1);
  const totalNs = Math.max(1, maxEnd - minStart);
  const totalMs = totalNs / 1e6;

  const rows = [];
  const walk = (nodes, depth) => {
    for (const n of nodes) {
      rows.push({ span: n, depth, hasChildren: n.children.length > 0 });
      if (n.children.length && !collapsedSpans.has(n.span_id)) walk(n.children, depth + 1);
    }
  };
  walk(buildSpanTree(spans), 0);

  const ruler = `<div class="tel-span-row tel-span-head">` +
    `<div>Span (${spans.length})</div>` +
    `<div class="tel-ruler"><span>0 ms</span><span>${esc(fmtMs(totalMs * 0.25))}</span><span>${esc(fmtMs(totalMs * 0.5))}</span><span>${esc(fmtMs(totalMs * 0.75))}</span><span>${esc(fmtMs(totalMs))}</span></div>` +
    `<div style="text-align:right">Duration</div></div>`;

  const body = rows.map(({ span: s, depth, hasChildren }) => {
    const left = ((s.start_ns - minStart) / totalNs) * 100;
    const width = Math.max(0.4, ((s.end_ns - s.start_ns) / totalNs) * 100);
    const offsetMs = (s.start_ns - minStart) / 1e6;
    const ttftPct = s.ttft_ms != null && s.duration_ms > 0 ? Math.min(100, (s.ttft_ms / s.duration_ms) * 100) : null;
    const label = `${s.name}${s.label && !s.name.includes(s.label) ? ` (${s.label})` : ''}`;
    const toggle = hasChildren
      ? `<button type="button" class="tel-toggle" data-toggle="${esc(s.span_id)}" title="Collapse/expand children">${collapsedSpans.has(s.span_id) ? '▸' : '▾'}</button>`
      : `<span class="tel-toggle-spacer"></span>`;
    const barTitle = `${label}\nStart: +${fmtMs(offsetMs)} | Duration: ${fmtMs(s.duration_ms)}${s.ttft_ms != null ? ` | TTFT: ${fmtMs(s.ttft_ms)}` : ''}`;
    const detailOpen = openSpanDetails.has(s.span_id);
    const detail = detailOpen
      ? `<div class="tel-span-detail" style="padding-left:${14 + depth * 18}px">` +
        `${s.error ? `<div style="color:var(--danger);font-weight:600">Error: ${esc(s.error)}</div>` : ''}` +
        `<div>Start: +${esc(fmtMs(offsetMs))} · Agent: ${esc(s.agent || '—')} · Status: ${esc(s.status)}</div>` +
        `<pre>${esc(JSON.stringify(s.attributes || {}, null, 2))}</pre></div>`
      : '';
    return `<div class="tel-span-row">` +
      `<div class="tel-span-name" style="padding-left:${depth * 18}px" title="${esc(label)}">${toggle}<span class="tel-badge kind">${esc(s.kind)}</span><span class="tel-span-label" data-detail="${esc(s.span_id)}">${esc(label)}</span></div>` +
      `<div class="tel-span-track" title="${esc(barTitle)}"><div class="tel-span-bar kind-${esc(s.kind)} ${s.status === 'ERROR' ? 'err' : ''}" style="left:${left}%;width:${width}%">` +
      `${ttftPct != null ? `<span class="tel-span-ttft" style="left:${ttftPct}%"></span>` : ''}</div></div>` +
      `<div class="tel-span-dur">${esc(fmtMs(s.duration_ms))}</div></div>${detail}`;
  }).join('');

  $('telTraceSpans').innerHTML = ruler + body;
}

async function loadTraceDetail(traceId) {
  const card = $('telTraceCard');
  card.style.display = 'flex';
  $('telTraceTitle').textContent = `Trace ${traceId}`;
  $('telTraceMeta').textContent = '';
  $('telTraceSpans').innerHTML = '<div style="padding:10px;color:var(--muted)">Loading trace…</div>';
  $('telTraceLogs').innerHTML = '';
  collapsedSpans.clear();
  openSpanDetails.clear();
  try {
    const res = await fetch(`api/telemetry/runs/${encodeURIComponent(traceId)}`);
    const d = await res.json();
    if (!res.ok) throw new Error(d.error || `HTTP ${res.status}`);
    activeTraceData = d;
    const spans = d.spans || [];
    const root = spans.find(s => !s.parent_span_id) || spans[0];
    if (root) {
      $('telTraceMeta').innerHTML =
        `<span>Total: <b>${esc(fmtMs(root.duration_ms))}</b></span>` +
        `<span>Spans: <b>${spans.length}</b></span>` +
        (root.ttft_ms != null ? `<span>Answer TTFT: <b>${esc(fmtMs(root.ttft_ms))}</b></span>` : '') +
        `<span>Status: <b>${esc(root.status)}</b></span>`;
    }
    renderTraceWaterfall();
    const logs = d.logs || [];
    $('telTraceLogs').innerHTML = logs.length
      ? logs.map(l => `<div style="font-size:12px;padding:3px 0;border-bottom:1px solid var(--line)"><b>${esc(l.level)}</b> [${esc(l.logger)}] ${esc(l.message)}</div>`).join('')
      : '<div style="font-size:12px;color:var(--muted)">No logs for this trace.</div>';
  } catch (err) {
    $('telTraceSpans').innerHTML = `<div style="padding:10px;color:var(--danger)">${esc(err.message)}</div>`;
  }
}

$('telTraceSpans').addEventListener('click', e => {
  const tog = e.target.closest('[data-toggle]');
  if (tog) {
    const id = tog.dataset.toggle;
    if (collapsedSpans.has(id)) collapsedSpans.delete(id); else collapsedSpans.add(id);
    renderTraceWaterfall();
    return;
  }
  const det = e.target.closest('[data-detail]');
  if (det) {
    const id = det.dataset.detail;
    if (openSpanDetails.has(id)) openSpanDetails.delete(id); else openSpanDetails.add(id);
    renderTraceWaterfall();
  }
});
$('telExpandAll').onclick = () => { collapsedSpans.clear(); renderTraceWaterfall(); };
$('telCollapseAll').onclick = () => {
  if (!activeTraceData) return;
  const parents = new Set((activeTraceData.spans || []).map(s => s.parent_span_id).filter(Boolean));
  parents.forEach(id => collapsedSpans.add(id));
  renderTraceWaterfall();
};

$('telRefresh').onclick = loadTelemetry;
$('telWindow').addEventListener('change', loadTelemetry);
$('telStatus').addEventListener('change', loadTelemetry);
$('telLogLevel').addEventListener('change', loadTelemetryLogs);
$('telLogQ').addEventListener('input', loadTelemetryLogs);
$('telTraceClose').onclick = () => { $('telTraceCard').style.display = 'none'; };
$('telRuns').addEventListener('click', e => { const tr = e.target.closest('tr[data-trace]'); if (tr) loadTraceDetail(tr.dataset.trace); });
$('telLogs').addEventListener('click', e => { const a = e.target.closest('a[data-trace]'); if (a) { e.preventDefault(); loadTraceDetail(a.dataset.trace); } });
