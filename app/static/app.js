// MyVoice Translator — 브라우저 클라이언트
const $ = (s) => document.querySelector(s);
const EMO_KO = { neutral: "평온", happy: "기쁨", sad: "슬픔", angry: "화남" };
const EMO_COLOR = { neutral: "var(--neutral)", happy: "var(--happy)", sad: "var(--sad)", angry: "var(--angry)" };

// ---------- 탭 ----------
document.querySelectorAll(".tabs button").forEach((b) =>
  b.addEventListener("click", () => {
    document.querySelectorAll(".tabs button").forEach((x) => x.classList.toggle("active", x === b));
    document.querySelectorAll(".tab").forEach((t) => t.classList.toggle("active", t.id === "tab-" + b.dataset.tab));
    if (b.dataset.tab === "eval") loadEval();
  })
);

// ---------- 마이크 (16 kHz mono PCM) ----------
const WORKLET = `class Cap extends AudioWorkletProcessor{process(i){const c=i[0][0];if(c)this.port.postMessage(c.slice(0));return true}}registerProcessor('cap',Cap)`;

// raw=true: 등록 녹음용. 브라우저의 에코·잡음 제거가 목소리 자체를 바꾸므로 끈다 (목소리 복제 품질).
// 실시간 번역은 스피커 소리가 다시 들어가는 것을 막기 위해 켜 둔다.
async function startMic(onPcm16k, raw = false) {
  const stream = await navigator.mediaDevices.getUserMedia({
    audio: { channelCount: 1, echoCancellation: !raw, noiseSuppression: !raw, autoGainControl: false },
  });
  const ctx = new AudioContext();
  await ctx.audioWorklet.addModule(URL.createObjectURL(new Blob([WORKLET], { type: "text/javascript" })));
  const src = ctx.createMediaStreamSource(stream);
  const node = new AudioWorkletNode(ctx, "cap");
  const ratio = ctx.sampleRate / 16000;
  let pos = 0, prev = 0;
  node.port.onmessage = (e) => {
    // 선형 보간으로 16 kHz 다운샘플 (청크 경계의 위상 유지)
    const x = e.data, out = [];
    while (pos < x.length) {
      const i = Math.floor(pos), f = pos - i;
      const a = i === 0 && f < 0 ? prev : x[i], b = i + 1 < x.length ? x[i + 1] : x[i];
      out.push(a + (b - a) * f);
      pos += ratio;
    }
    pos -= x.length; prev = x[x.length - 1];
    onPcm16k(Float32Array.from(out));
  };
  src.connect(node);
  return () => { stream.getTracks().forEach((t) => t.stop()); ctx.close(); };
}

function toInt16(f32) {
  const o = new Int16Array(f32.length);
  for (let i = 0; i < f32.length; i++) o[i] = Math.max(-1, Math.min(1, f32[i])) * 0x7fff;
  return o;
}

function encodeWav(f32, sr = 16000) {
  const pcm = toInt16(f32), buf = new ArrayBuffer(44 + pcm.length * 2), v = new DataView(buf);
  const w = (o, s) => [...s].forEach((c, i) => v.setUint8(o + i, c.charCodeAt(0)));
  w(0, "RIFF"); v.setUint32(4, 36 + pcm.length * 2, true); w(8, "WAVEfmt ");
  v.setUint32(16, 16, true); v.setUint16(20, 1, true); v.setUint16(22, 1, true);
  v.setUint32(24, sr, true); v.setUint32(28, sr * 2, true); v.setUint16(32, 2, true); v.setUint16(34, 16, true);
  w(36, "data"); v.setUint32(40, pcm.length * 2, true);
  new Int16Array(buf, 44).set(pcm);
  return new Blob([buf], { type: "audio/wav" });
}

const rmsDb = (f) => { let s = 0; for (const x of f) s += x * x; return 10 * Math.log10(s / f.length + 1e-12); };

// ---------- 프로필 ----------
async function loadProfiles(select) {
  const list = await (await fetch("/api/profiles")).json();
  const sel = $("#profileSel");
  sel.innerHTML = list.length ? "" : '<option value="">(등록된 프로필 없음)</option>';
  list.forEach((p) => sel.add(new Option(p.preset ? `[기본] ${p.label || p.name} · 공개 녹음 ${p.train_minutes || "?"}분 학습`
    : `${p.name} · ${p.emotions.map((e) => EMO_KO[e] || e).join("/")}`, p.name)));
  if (select) sel.value = select;
  sendConfig();
}
$("#profileSel").addEventListener("change", sendConfig);

// ---------- ① 등록 ----------
async function buildScriptCards() {
  const script = await (await fetch("/api/script")).json();
  const box = $("#scriptCards");
  for (const [emo, s] of Object.entries(script)) {
    const c = document.createElement("div");
    c.className = `card emo-${emo}`;
    c.innerHTML = `<div class="row"><h2>${s.label}</h2>${emo === "neutral" ? '<span class="pill">필수</span>' : ""}</div>
      <div class="script">${s.text}</div>
      <div class="row"><button class="recBtn">● 녹음</button><span class="muted status">녹음 전</span></div>`;
    box.appendChild(c);
    const btn = c.querySelector(".recBtn"), st = c.querySelector(".status");
    let stop = null, chunks = [], t0 = 0, timer = null;
    btn.onclick = async () => {
      const name = $("#enrollName").value.trim();
      if (!name) { alertMsg("화자 이름을 먼저 입력하세요"); return; }
      if (!stop) {
        chunks = []; t0 = Date.now();
        stop = await startMic((f) => chunks.push(f), true);
        btn.textContent = "■ 완료"; btn.classList.add("rec");
        timer = setInterval(() => (st.textContent = `녹음 중 ${((Date.now() - t0) / 1000).toFixed(1)}초`), 200);
      } else {
        stop(); stop = null; clearInterval(timer);
        btn.textContent = "● 다시 녹음(추가)"; btn.classList.remove("rec");
        const all = new Float32Array(chunks.reduce((n, c) => n + c.length, 0));
        let o = 0; chunks.forEach((c) => { all.set(c, o); o += c.length; });
        const fd = new FormData();
        fd.append("name", name); fd.append("emotion", emo); fd.append("file", encodeWav(all), "clip.wav");
        st.textContent = "업로드 중…";
        const r = await (await fetch("/api/enroll/clip", { method: "POST", body: fd })).json();
        if (r.error) { st.textContent = "⚠ " + r.error; return; }
        const p = r.prosody;
        st.innerHTML = `✓ ${r.seconds}초 저장 · 평균 피치 ${p.f0_mean_hz.toFixed(0)} Hz · 말 속도 ${p.speech_rate ? p.speech_rate.toFixed(1) : "-"} 음절/초 · 음량 ${p.energy_db.toFixed(1)} dB`;
      }
    };
  }
}

$("#buildBtn").onclick = async () => {
  const name = $("#enrollName").value.trim();
  if (!name) return alertMsg("화자 이름을 먼저 입력하세요");
  $("#buildBtn").disabled = true;
  $("#buildStatus").textContent = "벡터 추출 중… (GPU에서 10~30초)";
  const fd = new FormData(); fd.append("name", name);
  const r = await (await fetch("/api/enroll/build", { method: "POST", body: fd })).json();
  $("#buildBtn").disabled = false;
  if (r.error) { $("#buildStatus").textContent = "⚠ " + r.error; return; }
  $("#buildStatus").textContent = `✓ 완료: ${r.emotions.map((e) => EMO_KO[e]).join(", ")} 프로필 저장`;
  await loadProfiles(r.name || name.replace(/[^0-9A-Za-z가-힣_-]/g, "_"));
};

function alertMsg(m) { $("#buildStatus").textContent = "⚠ " + m; }

// ---------- ② 실시간 ----------
let ws = null, stopLive = null;
const cards = {};          // 발화 id → 카드
let cur = null;            // 지금 오디오를 받는 발화 {id, stream, meta, chunks}
let outCtx = null, nextTime = 0, playChain = Promise.resolve();
let htmlPlaying = false;
const isPlaying = () => htmlPlaying || (outCtx && outCtx.currentTime < nextTime + 0.25);

function sendConfig() {
  if (ws && ws.readyState === 1)
    ws.send(JSON.stringify({ type: "config", profile: $("#profileSel").value || null,
      transfer: $("#transferChk").checked, evaluate: $("#evalChk").checked,
      stream: $("#streamChk").checked, emotion: $("#emoSel").value || null }));
}
["#transferChk", "#evalChk", "#emoSel", "#streamChk"].forEach((s) => $(s).addEventListener("change", sendConfig));

function cardFor(id) { return cards[id] || (cards[id] = addCard("")); }

function connect() {
  return new Promise((res, rej) => {
    ws = new WebSocket(`${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/ws`);
    ws.binaryType = "arraybuffer";
    ws.onopen = () => { sendConfig(); res(); };
    ws.onerror = rej;
    ws.onclose = () => { if (stopLive) toggleLive(); };
    ws.onmessage = (e) => {
      if (typeof e.data !== "string") return onAudio(e.data);
      const m = JSON.parse(e.data);
      if (m.type === "vad") { $("#vadState").textContent = m.speech ? "말하는 중" : "대기"; $("#vadState").classList.toggle("on", m.speech); }
      else if (m.type === "processing") { cards[m.id] = addCard(`<div class="ko">… 번역 중 (${m.seconds}초 발화)</div>`); }
      else if (m.type === "meta") { cur = { id: m.id, stream: true, meta: m, chunks: [] }; renderCard(cardFor(m.id), m); }
      else if (m.type === "result") { cur = { id: m.id, stream: false, meta: m }; renderCard(cardFor(m.id), m); }
      else if (m.type === "done") { onDone(m); }
      else if (m.type === "error") { cardFor(m.id).innerHTML = `<div class="ko">⚠ ${m.message}</div>`; }
      else if (m.type === "empty") { cards[m.id] && cards[m.id].remove(); delete cards[m.id]; }
    };
  });
}

function addCard(html) {
  const d = document.createElement("div");
  d.className = "turn"; d.innerHTML = html;
  $("#log").prepend(d);
  return d;
}

function timingHtml(r) {
  const t = r.timings || {};
  const f = (v) => (v == null ? "…" : v + "ms");
  return `<span>STT ${f(t.stt_ms)}</span><span>특징 ${f(t.prosody_ms)}</span>
    <span>번역 ${f(t.translate_ms)}${r.translator ? " (" + r.translator.replace("gemini-", "") + ")" : ""}</span>
    <span>합성 ${f(t.tts_ms)}</span>${t.post_ms != null ? `<span>보정 ${t.post_ms}ms</span>` : ""}
    <b>첫 소리까지 ${f(t.first_audio_ms)}</b><span>총 ${f(t.total_ms)}</span>
    ${r.speaker_similarity != null ? `<span>화자 유사도 ${r.speaker_similarity}</span><span>출력 감정 ${EMO_KO[r.out_emotion] || "-"}</span>` : ""}`;
}

function renderCard(card, r) {
  const bars = Object.entries(r.scores).map(([k, v]) => `<div style="width:${v * 100}%;background:${EMO_COLOR[k]}" title="${EMO_KO[k]} ${(v * 100).toFixed(0)}%"></div>`).join("");
  const d = r.delta, a = r.adjust;
  card.innerHTML = `
    <div class="ko">${r.text}</div>
    <div class="en">${r.translation}</div>
    <span class="badge b-${r.emotion}">${EMO_KO[r.emotion]} ${(r.confidence * 100).toFixed(0)}%</span>
    ${r.emotion_transfer ? "" : '<span class="pill">감정 반영 끔</span>'}
    <div class="bars">${bars}</div>
    <div class="meta">
      <span>피치 ${d.pitch_st > 0 ? "+" : ""}${d.pitch_st} 반음</span><span>억양폭 ×${d.pitch_var}</span>
      <span>음량 ${d.energy_db > 0 ? "+" : ""}${d.energy_db} dB</span><span>속도 ×${d.rate}</span>
      <span>→ 영어 목표 ${a.target_rate} 음절/초, speed ${a.speed}${a.pitch_shift_st ? ", 피치보정 " + a.pitch_shift_st + " 반음" : ""}</span>
    </div>
    <div class="meta timing">${timingHtml(r)}</div>
    <div class="player"></div>`;
}

function ensureOut() {
  if (!outCtx) outCtx = new AudioContext();
  if (outCtx.state === "suspended") outCtx.resume();
  return outCtx;
}

function onAudio(buf) {
  if (!cur) return;
  if (!cur.stream) return playFull(buf);
  // 스트리밍: 청크를 받는 즉시 이어서 재생 (순서 보장)
  const c = cur;
  playChain = playChain.then(async () => {
    const ctx = ensureOut();
    const ab = await ctx.decodeAudioData(buf.slice(0));
    c.chunks.push(ab.getChannelData(0).slice());
    const src = ctx.createBufferSource();
    src.buffer = ab; src.connect(ctx.destination);
    const at = Math.max(nextTime, ctx.currentTime + 0.03);
    src.start(at); nextTime = at + ab.duration;
  });
}

function onDone(m) {
  const c = cur;
  if (!c || c.id !== m.id) return;
  c.meta.timings = m.timings;
  const card = cardFor(m.id);
  card.querySelector(".timing").innerHTML = timingHtml(c.meta);
  playChain = playChain.then(() => {  // 다시 듣기용으로 청크를 하나의 WAV로 합침
    const n = c.chunks.reduce((s, x) => s + x.length, 0), all = new Float32Array(n);
    let o = 0; c.chunks.forEach((x) => { all.set(x, o); o += x.length; });
    const url = URL.createObjectURL(encodeWav(all, outCtx ? outCtx.sampleRate : 24000));
    card.querySelector(".player").innerHTML = `<audio controls src="${url}"></audio>`;
  });
}

function playFull(buf) {
  const card = cardFor(cur.id);
  const url = URL.createObjectURL(new Blob([buf], { type: "audio/wav" }));
  card.querySelector(".player").innerHTML = `<audio controls src="${url}"></audio>`;
  const a = card.querySelector("audio");
  htmlPlaying = true;
  a.onended = a.onpause = () => (htmlPlaying = false);
  a.play().catch(() => (htmlPlaying = false));
}

async function toggleLive() {
  if (stopLive) {
    stopLive(); stopLive = null;
    if (ws && ws.readyState === 1) { ws.send(JSON.stringify({ type: "flush" })); setTimeout(() => ws && ws.close(), 15000); }
    $("#micBtn").textContent = "● 시작"; $("#micBtn").classList.remove("rec");
    $("#meterBar").style.width = "0";
    return;
  }
  if (!$("#profileSel").value) { addCard('<div class="ko">⚠ 먼저 ① 사전 등록에서 프로필을 만들어 주세요</div>'); return; }
  ensureOut(); // 버튼 클릭 시점에 오디오 출력 허용
  if (!ws || ws.readyState !== 1) await connect();
  let acc = [], n = 0;
  stopLive = await startMic((f) => {
    $("#meterBar").style.width = Math.max(0, Math.min(100, (rmsDb(f) + 60) * 1.8)) + "%";
    if (isPlaying()) return; // 출력 재생 중에는 마이크 전송 중단 (자기 목소리 재입력 방지)
    acc.push(f); n += f.length;
    if (n >= 1600) { // 100 ms 단위 전송
      const all = new Float32Array(n); let o = 0;
      acc.forEach((c) => { all.set(c, o); o += c.length; });
      ws.readyState === 1 && ws.send(toInt16(all).buffer);
      acc = []; n = 0;
    }
  });
  $("#micBtn").textContent = "■ 정지"; $("#micBtn").classList.add("rec");
}
$("#micBtn").onclick = toggleLive;

// ---------- ③ 평가 ----------
async function loadEval() {
  const { summary: s } = await (await fetch("/api/metrics")).json();
  const f = (v, p = "") => (v == null ? "-" : v + p);
  $("#summary").innerHTML = !s.n ? '<p class="muted">아직 기록이 없어요</p>' : `
    <div class="stat"><b>${s.n}</b><span>발화 수</span></div>
    <div class="stat"><b>${f(s.speaker_similarity_mean)}</b><span>화자 유사도 (코사인)</span></div>
    <div class="stat"><b>${s.emotion_fidelity == null ? "-" : (s.emotion_fidelity * 100).toFixed(0) + "%"}</b><span>감정 전달 정확도</span></div>
    <div class="stat"><b>${f(s.latency_ms_mean, "ms")}</b><span>첫 소리까지 평균 (p90 ${f(s.latency_ms_p90, "ms")})</span></div>`;
}
$("#refreshEval").onclick = loadEval;

buildScriptCards();
loadProfiles();
