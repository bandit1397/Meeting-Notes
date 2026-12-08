"use strict";

const $ = (s) => document.querySelector(s);
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const ts = (sec) => {
  sec = Math.floor(sec || 0);
  const h = Math.floor(sec / 3600), m = Math.floor((sec % 3600) / 60), s = sec % 60;
  return (h ? h + ":" : "") + String(m).padStart(2, "0") + ":" + String(s).padStart(2, "0");
};
const STATUS = { queued: "대기", transcribing: "음성 인식 중", diarizing: "화자 분리 중", done: "완료", error: "오류" };

const LANG_NAMES = {
  ko: "한국어", en: "영어", ja: "일본어", zh: "중국어", vi: "베트남어", th: "태국어", ru: "러시아어",
  es: "스페인어", fr: "프랑스어", de: "독일어", id: "인도네시아어", tl: "필리핀어(타갈로그)", uz: "우즈베크어",
  mn: "몽골어", ne: "네팔어", km: "크메르어", ar: "아랍어", hi: "힌디어", pt: "포르투갈어", it: "이탈리아어",
  ms: "말레이어", my: "미얀마어", kk: "카자흐어", uk: "우크라이나어", bn: "벵골어", si: "싱할라어",
  ur: "우르두어", fa: "페르시아어", tr: "튀르키예어", lo: "라오어",
};
const LANG_ORDER = ["en", "ko", "ja", "zh", "vi", "th", "ru", "uz", "mn", "ne", "km", "id", "tl", "my"];
const langName = (c) => LANG_NAMES[c] || c;
function langOptions(langs, selected) {
  const ordered = [...LANG_ORDER.filter((c) => langs.includes(c)), ...langs.filter((c) => !LANG_ORDER.includes(c)).sort((a, b) => langName(a).localeCompare(langName(b), "ko"))];
  return ordered.map((c) => `<option value="${c}" ${c === selected ? "selected" : ""}>${esc(langName(c))}</option>`).join("");
}
window.languages = [];

// translation targets: one-way language, or two-way "ko<>xx" pair
function targetName(t) {
  if (!t) return "";
  if (t.includes("<>")) { const [a, b] = t.split("<>"); return `${langName(a)}↔${langName(b)}`; }
  return langName(t);
}
function targetOptions(langs, selected) {
  const others = LANG_ORDER.filter((c) => c !== "ko" && langs.includes(c));
  const pairs = others.map((c) => `ko<>${c}`);
  if (selected?.includes("<>") && !pairs.includes(selected)) pairs.push(selected);
  return `<optgroup label="양방향 통역">${pairs.map((p) => `<option value="${p}" ${p === selected ? "selected" : ""}>${esc(targetName(p))}</option>`).join("")}</optgroup>
    <optgroup label="한 방향 번역">${langOptions(langs, selected)}</optgroup>`;
}


let current = null;   // selected meeting id
let pollTimer = null;

async function api(path, opts = {}) {
  const r = await fetch(path, opts);
  if (!r.ok) {
    let msg = r.statusText;
    try { msg = (await r.json()).detail || msg; } catch {}
    throw new Error(msg);
  }
  return r.json();
}
const patch = (path, body) => api(path, { method: "PATCH", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });

// ---------- system status ----------
async function loadStatus() {
  try {
    const s = await api("/api/status");
    $("#sys").textContent = `자막: ${s.live_model} · 최종: ${s.stt_model} · 화자 분리: ${s.diarization ? "사용" : "모델 없음"} · 요약(Ollama): ${s.ollama ? s.llm_model : "미설치"}`;
    window.ollamaReady = s.ollama;
    window.languages = s.languages || [];
    $("#translate").insertAdjacentHTML("beforeend", targetOptions(window.languages));
  } catch { $("#sys").textContent = "서버 연결 실패"; }
}

// ---------- list ----------
async function loadList() {
  const items = await api("/api/meetings");
  $("#list").innerHTML = items.map((m) => `
    <li data-id="${m.id}" class="${m.id === current ? "active" : ""}">
      <div class="t">${esc(m.title)}<span class="badge ${m.status}">${STATUS[m.status] || m.status}${m.status === "transcribing" || m.status === "diarizing" ? " " + Math.round(m.progress * 100) + "%" : ""}</span></div>
      <div class="muted">${esc(m.created_at.replace("T", " "))}${m.duration_s ? " · " + ts(m.duration_s) : ""}</div>
    </li>`).join("") || `<li class="muted">아직 회의가 없습니다</li>`;
  return items;
}
$("#list").addEventListener("click", (e) => {
  const li = e.target.closest("li[data-id]");
  if (li) select(Number(li.dataset.id));
});

// ---------- detail ----------
async function select(id) {
  current = id;
  await render(true);
  loadList();
}

function speakerColor(label, labels) {
  return `var(--s${labels.indexOf(label) % 6})`;
}

function mdToHtml(md) {
  // minimal Markdown: headings, bullets, checkboxes, bold
  const lines = esc(md).split("\n");
  let html = "", inList = false;
  for (const raw of lines) {
    const line = raw.replace(/\*\*(.+?)\*\*/g, "<b>$1</b>");
    const li = line.match(/^\s*[-*]\s+(\[[ x]\]\s*)?(.*)$/);
    if (li) {
      if (!inList) { html += "<ul>"; inList = true; }
      html += `<li>${li[1] ? (li[1].includes("x") ? "☑ " : "☐ ") : ""}${li[2]}</li>`;
      continue;
    }
    if (inList) { html += "</ul>"; inList = false; }
    const h = line.match(/^(#{1,4})\s+(.*)$/);
    if (h) html += `<h3>${h[2]}</h3>`;
    else if (line.trim()) html += `<p>${line}</p>`;
  }
  return html + (inList ? "</ul>" : "");
}

async function render(full) {
  if (current == null) return;
  let m;
  try { m = await api(`/api/meetings/${current}`); }
  catch { $("#detail").innerHTML = `<p class="muted">회의를 불러올 수 없습니다.</p>`; return; }
  const busy = m.status !== "done" && m.status !== "error";
  const det = $("#detail");

  if (busy) {
    det.dataset.id = "";
    det.innerHTML = `
      <div class="dtitle">${esc(m.title)}</div>
      <p>${STATUS[m.status]}… ${Math.round(m.progress * 100)}%</p>
      <div class="progress"><div style="width:${m.progress * 100}%"></div></div>
      <p class="muted">처음 실행 시 모델을 불러오느라 시간이 더 걸립니다. 1분 녹음 기준 약 15~30초.</p>`;
    schedulePoll();
    return;
  }
  if (m.status === "error") {
    det.dataset.id = "";
    det.innerHTML = `<div class="dtitle">${esc(m.title)}</div><p class="badge error">오류</p><pre class="muted">${esc(m.error)}</pre>
      <button class="danger" id="del">삭제</button>`;
    $("#del").onclick = () => del(m.id);
    return;
  }
  if (m.summarizing || m.translating) schedulePoll();
  // Keep audio element (and playback position) when only the summary changed
  if (!full && det.dataset.id == m.id && det.dataset.tr === trKey(m)) { renderSummary(m); return; }

  const labels = Object.keys(m.speakers).sort();
  const trLang = $("#trlang")?.value || m.translating || m.translate_to || Object.keys(m.translations)[0] || "en";
  const tr = m.translations[trLang] || {};
  const keepTime = !full && det.dataset.id == m.id ? $("#player")?.currentTime : 0;
  det.dataset.id = m.id;
  det.dataset.tr = trKey(m);
  det.innerHTML = `
    <input class="dtitle" id="dtitle" value="${esc(m.title)}">
    <div class="muted">${esc(m.created_at.replace("T", " "))} · ${ts(m.duration_s)} · ${esc(m.stt_model || "")}</div>
    <audio id="player" controls preload="metadata" src="/api/meetings/${m.id}/audio"></audio>
    <div class="toolbar">
      <button id="sum" class="primary">AI 요약</button>
      <select id="trlang">${targetOptions(window.languages, trLang)}</select>
      <button id="trbtn" ${m.translating ? "disabled" : ""}>${m.translating ? "번역 중…" : "번역"}</button>
      <a id="export" href="/api/meetings/${m.id}/export.md?lang=${encodeURIComponent(trLang)}"><button>Markdown 내보내기</button></a>
      <button id="del" class="danger">삭제</button>
    </div>
    <div id="summary"></div>
    <h2>참석자 <span class="muted">(이름을 바꾸면 전체에 반영)</span></h2>
    <div class="speakers">${labels.map((l) =>
      `<input data-label="${esc(l)}" value="${esc(m.speakers[l])}" style="border-left-color:${speakerColor(l, labels)}">`).join("")}</div>
    <h2>녹취록 <span class="muted">(문장을 클릭해 수정, 시간을 클릭해 재생)</span></h2>
    <div id="segs">${m.segments.map((s) => `
      <div class="seg" data-start="${s.start_s}" data-end="${s.end_s}">
        <div class="ts">${ts(s.start_s)}</div>
        <div>
          <div class="who" data-label="${esc(s.speaker)}" style="color:${speakerColor(s.speaker, labels)}">${esc(m.speakers[s.speaker] || s.speaker)}</div>
          <div class="txt" contenteditable="true" data-id="${s.id}">${esc(s.text)}</div>
          ${tr[s.id] ? `<div class="tr">${esc(tr[s.id])}</div>` : ""}
        </div>
      </div>`).join("") || `<p class="muted">인식된 발화가 없습니다.</p>`}</div>`;

  renderSummary(m);
  const player = $("#player");
  if (keepTime) player.currentTime = keepTime;
  $("#trlang").onchange = () => render(true);
  $("#trbtn").onclick = async () => {
    try { await api(`/api/meetings/${m.id}/translate`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ target: $("#trlang").value }) }); render(true); }
    catch (e) { alertBox(e.message); }
  };
  $("#dtitle").onchange = async (e) => { await patch(`/api/meetings/${m.id}`, { title: e.target.value }); loadList(); };
  $("#del").onclick = () => del(m.id);
  $("#sum").onclick = summarize;
  det.querySelectorAll(".speakers input").forEach((inp) => inp.onchange = async () => {
    await patch(`/api/meetings/${m.id}/speakers/${encodeURIComponent(inp.dataset.label)}`, { name: inp.value });
    det.querySelectorAll(`.who[data-label="${CSS.escape(inp.dataset.label)}"]`).forEach((w) => w.textContent = inp.value);
  });
  det.querySelectorAll(".seg .ts").forEach((el) => el.onclick = () => {
    player.currentTime = Number(el.parentElement.dataset.start); player.play();
  });
  det.querySelectorAll(".seg .txt").forEach((el) => {
    el.dataset.orig = el.textContent;
    el.onblur = async () => {
      if (el.textContent === el.dataset.orig) return;
      await patch(`/api/meetings/${m.id}/segments/${el.dataset.id}`, { text: el.textContent.trim() });
      el.dataset.orig = el.textContent;
    };
  });
  const segEls = [...det.querySelectorAll(".seg")];
  player.ontimeupdate = () => {
    const t = player.currentTime;
    segEls.forEach((s) => s.classList.toggle("playing", t >= s.dataset.start && t < s.dataset.end));
  };
}

const trKey = (m) => `${m.translating || ""}|${Object.entries(m.translations).map(([k, v]) => k + Object.keys(v).length).join(",")}`;

function renderSummary(m) {
  const box = $("#summary"), btn = $("#sum");
  if (!box) return;
  if (m.summarizing) { box.innerHTML = `<div class="summary"><p>AI 요약 작성 중… (CPU에서는 몇 분 걸릴 수 있습니다)</p></div>`; btn.disabled = true; return; }
  btn.disabled = false;
  btn.textContent = m.summary_md ? "AI 요약 다시 만들기" : "AI 요약";
  box.innerHTML = m.summary_md ? `<div class="summary">${mdToHtml(m.summary_md)}</div>` : "";
}

async function summarize() {
  if (!window.ollamaReady) {
    alertBox("요약 기능을 쓰려면 Ollama를 설치하고 모델을 받아야 합니다. (README 참고)");
    return;
  }
  try { await api(`/api/meetings/${current}/summary`, { method: "POST" }); render(false); }
  catch (e) { alertBox(e.message); }
}

function alertBox(msg) {
  const box = $("#summary");
  if (box) box.innerHTML = `<div class="summary"><p>${esc(msg)}</p></div>`;
}

async function del(id) {
  if (!confirm("이 회의와 녹음 파일을 삭제할까요?")) return;
  await api(`/api/meetings/${id}`, { method: "DELETE" });
  current = null;
  $("#detail").innerHTML = `<p class="muted">삭제했습니다.</p>`;
  loadList();
}

function schedulePoll() {
  clearTimeout(pollTimer);
  pollTimer = setTimeout(async () => { await loadList(); await render(false); }, 1500);
}

// ---------- upload ----------
async function upload(blob, filename) {
  const fd = new FormData();
  fd.append("file", blob, filename);
  fd.append("title", $("#title").value);
  fd.append("num_speakers", $("#speakers").value);
  fd.append("language", $("#language").value);
  fd.append("translate_to", $("#translate").value);
  $("#upmsg").textContent = "업로드 중…";
  try {
    const { id } = await api("/api/meetings", { method: "POST", body: fd });
    $("#upmsg").textContent = "";
    $("#title").value = "";
    await select(id);
  } catch (e) { $("#upmsg").textContent = "업로드 실패: " + e.message; }
}
$("#file").onchange = (e) => {
  const f = e.target.files[0];
  if (f) upload(f, f.name);
  e.target.value = "";
};

// ---------- live recording with captions ----------
// Mic → AudioWorklet (16 kHz mono) → int16 PCM over WebSocket → server VAD + STT → captions.
// When recording stops the server saves the audio and starts the accurate pass automatically.
const WORKLET = `
class PcmTap extends AudioWorkletProcessor {
  process(inputs) {
    const ch = inputs[0] && inputs[0][0];
    if (ch) this.port.postMessage(ch.slice(0));
    return true;
  }
}
registerProcessor("pcm-tap", PcmTap);`;

let live = null;   // { ws, ctx, stream, node, tick, start }

function liveView() {
  current = null;
  const det = $("#detail");
  det.dataset.id = "";
  det.innerHTML = `
    <div class="dtitle">● 실시간 자막 <span id="livetime" class="muted"></span></div>
    <p id="livestatus" class="muted">연결 중…</p>
    <div id="captions" class="captions"></div>
    <div id="partial" class="partial"></div>`;
}

function addCaption(ev) {
  const box = $("#captions");
  if (!box) return;
  const div = document.createElement("div");
  div.className = "seg";
  div.dataset.start = ev.start;
  const lang = ev.lang && ev.lang !== $("#language").value ? ` <span class="muted">[${esc(langName(ev.lang))}]</span>` : "";
  div.innerHTML = `<div class="ts">${ts(ev.start)}</div><div><div class="txt">${esc(ev.text)}${lang}</div></div>`;
  box.appendChild(div);
  div.scrollIntoView({ block: "end", behavior: "smooth" });
}

function setRecUi(on) {
  $("#rec").textContent = on ? "■ 녹음 종료" : "● 녹음 시작";
  $("#rec").className = on ? "recording" : "primary";
  $("#rectime").textContent = "";
}

async function startLive() {
  if (!navigator.mediaDevices?.getUserMedia || !window.AudioWorkletNode) {
    $("#upmsg").textContent = "이 브라우저/주소에서는 녹음을 쓸 수 없습니다 (휴대폰은 HTTPS 필요).";
    return;
  }
  let stream;
  try {
    stream = await navigator.mediaDevices.getUserMedia({
      audio: { channelCount: 1, echoCancellation: false, noiseSuppression: false, autoGainControl: true },
    });
  } catch (e) { $("#upmsg").textContent = "마이크 사용 권한이 필요합니다: " + e.message; return; }

  liveView();
  const ws = new WebSocket(`${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/ws/live`);
  ws.binaryType = "arraybuffer";
  live = { ws, stream, start: Date.now(), ready: false };
  setRecUi(true);
  live.tick = setInterval(() => {
    const t = ts((Date.now() - live.start) / 1000);
    $("#rectime").textContent = t;
    const lt = $("#livetime"); if (lt) lt.textContent = t;
  }, 500);

  ws.onopen = () => ws.send(JSON.stringify({
    type: "start", title: $("#title").value, num_speakers: Number($("#speakers").value),
    language: $("#language").value, translate_to: $("#translate").value,
  }));
  ws.onmessage = async (msg) => {
    const ev = JSON.parse(msg.data);
    const st = $("#livestatus");
    if (ev.type === "status" && st) st.textContent = ev.text;
    else if (ev.type === "ready") {
      if (st) st.textContent = `자막 모델: ${ev.model} (${ev.device === "cuda" ? "GPU" : "CPU"}) · 말을 잠시 멈추면 문장이 확정됩니다`;
      await startAudio();
    } else if (ev.type === "partial") { const p = $("#partial"); if (p) p.textContent = ev.text; }
    else if (ev.type === "final") addCaption(ev);
    else if (ev.type === "translation") {
      const seg = [...document.querySelectorAll("#captions .seg")].find((d) => Number(d.dataset.start) === ev.start);
      if (seg) {
        seg.lastElementChild.insertAdjacentHTML("beforeend", `<div class="tr">${esc(ev.text)}</div>`);
        seg.scrollIntoView({ block: "end" });
      }
    }
    else if (ev.type === "error") { if (st) st.textContent = ev.text; stopAudio(); }
    else if (ev.type === "saved") {
      $("#title").value = "";
      if (ev.id) await select(ev.id); else { $("#detail").innerHTML = `<p class="muted">녹음이 너무 짧아 저장하지 않았습니다.</p>`; loadList(); }
    }
  };
  ws.onclose = () => { stopAudio(); setRecUi(false); live = null; };
  ws.onerror = () => { const st = $("#livestatus"); if (st) st.textContent = "서버 연결 오류"; };
}

async function startAudio() {
  if (!live) return;
  const ctx = new AudioContext({ sampleRate: 16000 });
  await ctx.audioWorklet.addModule(URL.createObjectURL(new Blob([WORKLET], { type: "application/javascript" })));
  const src = ctx.createMediaStreamSource(live.stream);
  const node = new AudioWorkletNode(ctx, "pcm-tap");
  let pending = [], count = 0;
  node.port.onmessage = (e) => {
    pending.push(e.data); count += e.data.length;
    if (count < 1600) return;               // send every ~100 ms
    const pcm = new Int16Array(count);
    let o = 0;
    for (const f of pending) for (let i = 0; i < f.length; i++) {
      const v = Math.max(-1, Math.min(1, f[i]));
      pcm[o++] = v < 0 ? v * 0x8000 : v * 0x7fff;
    }
    pending = []; count = 0;
    if (live?.ws.readyState === WebSocket.OPEN) live.ws.send(pcm.buffer);
  };
  src.connect(node);
  Object.assign(live, { ctx, node, ready: true });
}

function stopAudio() {
  if (!live) return;
  clearInterval(live.tick);
  live.stream?.getTracks().forEach((t) => t.stop());
  live.node?.disconnect();
  live.ctx?.close();
  live.ctx = null; live.node = null;
}

$("#rec").onclick = () => {
  if (!live) { startLive(); return; }
  const st = $("#livestatus"); if (st) st.textContent = "저장하고 정밀 분석을 시작합니다…";
  stopAudio();
  if (live.ws.readyState === WebSocket.OPEN) live.ws.send(JSON.stringify({ type: "stop" }));
  $("#rec").disabled = true;
  setTimeout(() => ($("#rec").disabled = false), 1500);
};

loadStatus();
loadList();
